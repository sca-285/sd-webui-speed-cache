"""TeaCache and First-Block Cache for transformer (DiT) models.

Rather than copying each model's forward, the model's own blocks are wrapped
(an instance-level `forward`, so weight names and LoRA patching are
untouched). During a cached pass the model's forward runs as usual, but the
blocks pass their input straight through and the last one adds the cached
residual, so embeddings, ControlNet, patches and the output layer stay the
host's own code.

Block kinds (how a block takes and returns the hidden state):

  flux_double  img=, txt= -> (img, txt)           Flux, Chroma
  flux_single  x (text + image tokens) -> x       Flux, Chroma
  qwen         hidden_states=, encoder_hidden_states= -> (txt, img)
  single       x -> x                             Wan, Lumina 2, Z-Image, Anima, Krea, ERNIE

The residual is measured on the image tokens: for Flux and Chroma the last
single block's output minus its text tokens.
"""

from __future__ import annotations

import inspect

import torch

from .core import COEFFICIENTS, TEACACHE


class Unsupported(Exception):
    pass


def _modlist(obj, name):
    m = getattr(obj, name, None)
    return m if isinstance(m, torch.nn.ModuleList) and len(m) > 0 else None


def family_of(dm):
    """Model family of a diffusion model object, or None."""
    if hasattr(dm, "input_blocks") and hasattr(dm, "output_blocks"):
        n = len(dm.input_blocks)
        return "sdxl" if n == 9 else ("sd1" if n == 12 else None)
    where = (type(dm).__name__ + " " + type(dm).__module__).lower()
    if _modlist(dm, "double_blocks") is not None or _modlist(dm, "single_blocks") is not None:
        return "chroma" if "chroma" in where else ("flux" if "flux" in where else "dit")
    if "qwen" in where and _modlist(dm, "transformer_blocks") is not None:
        return "qwen"
    if ".wan" in where or "wan" in type(dm).__name__.lower():
        return "wan"
    if "lumina" in where or "nextdit" in where:
        return "zimage" if _is_zimage(dm) else "lumina"
    for key in ("anima", "krea", "ernie"):
        if key in where:
            return key
    for name in ("blocks", "layers", "transformer_blocks"):
        if _modlist(dm, name) is not None:
            return "dit"
    return None


def _is_zimage(dm):
    try:
        return any(getattr(m, "z_image_modulation", False) for m in dm.modules()) or \
            dm.t_embedder.mlp[-1].out_features == 256
    except Exception:
        return False


def _layout(dm, family):
    """[(ModuleList, kind)] in execution order."""
    if family in ("flux", "chroma", "dit") and (_modlist(dm, "double_blocks") is not None
                                               or _modlist(dm, "single_blocks") is not None):
        out = []
        if _modlist(dm, "double_blocks") is not None:
            out.append((dm.double_blocks, "flux_double"))
        if _modlist(dm, "single_blocks") is not None:
            out.append((dm.single_blocks, "flux_single"))
        return out
    if family == "qwen":
        return [(dm.transformer_blocks, "qwen")]
    for name in ("blocks", "layers", "transformer_blocks"):
        m = _modlist(dm, name)
        if m is not None:
            return [(m, "single")]
    raise Unsupported(f"no transformer blocks found on {type(dm).__name__}")


def _skipped(dm):
    """Indices the host never runs (Chroma's skip_mmdit / skip_dit)."""
    return set(getattr(dm, "skip_mmdit", None) or []), set(getattr(dm, "skip_dit", None) or [])


def coefficients_for(dm, family):
    """(key, coefficients) for TeaCache's rescaling, or (None, None)."""
    if family == "flux":
        blk = dm.double_blocks[0] if _modlist(dm, "double_blocks") is not None else None
        if blk is not None and hasattr(blk, "img_mod") and not getattr(dm, "global_modulation", False):
            return "flux", COEFFICIENTS["flux"]
    if family == "lumina":
        return "lumina", COEFFICIENTS["lumina"]
    if family == "wan":
        dim = getattr(dm, "dim", None)
        i2v = getattr(dm, "img_emb", None) is not None
        key = {1536: "wan_t2v_1.3b", 5120: "wan_i2v_14b" if i2v else "wan_t2v_14b"}.get(dim)
        if key:
            return key, COEFFICIENTS[key]
    return None, None


class Adapter:
    """Wraps the blocks of one model; the wrappers ask `session_of(model)` whether to act."""

    def __init__(self, dm, family, session_of):
        self.dm = dm
        self.family = family
        self.session_of = session_of
        self.coeff_key, self.coefficients = coefficients_for(dm, family)
        layout = _layout(dm, family)
        skip_double, skip_single = _skipped(dm)
        self.order = []            # (block, kind) in execution order
        for mlist, kind in layout:
            skip = skip_double if kind == "flux_double" else (skip_single if kind == "flux_single" else set())
            for i, blk in enumerate(mlist):
                if i not in skip:
                    self.order.append((blk, kind))
        if not self.order:
            raise Unsupported("no blocks")
        self.first = self.order[0][0]
        self.last = self.order[-1][0]
        self.originals = {}
        for blk, kind in self.order:
            self._wrap(blk, kind)

    # ----------------------------------------------------------- arguments
    @staticmethod
    def _params(fn):
        try:
            return list(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return []

    def _get(self, blk, args, kwargs, name, pos):
        if name in kwargs:
            return kwargs[name]
        names = self.originals[blk][1]
        if name in names:
            i = names.index(name)
            if i < len(args):
                return args[i]
        if pos is not None and pos < len(args):
            return args[pos]
        return None

    def _stream(self, blk, kind, args, kwargs):
        """(image-token tensor, text tensor or None) a block receives."""
        if kind == "flux_double":
            return self._get(blk, args, kwargs, "img", 0), self._get(blk, args, kwargs, "txt", 1)
        if kind == "qwen":
            return (self._get(blk, args, kwargs, "hidden_states", 0),
                    self._get(blk, args, kwargs, "encoder_hidden_states", 1))
        names = self.originals[blk][1]
        first = names[0] if names else None
        x = kwargs.get(first) if first in kwargs else (args[0] if args else None)
        return x, None

    @staticmethod
    def _image_of(kind, out, txt_len):
        if kind == "flux_double":
            return out[0]
        if kind == "qwen":
            return out[1]
        if kind == "flux_single" and txt_len:
            return out[:, txt_len:]
        return out

    @staticmethod
    def _identity(kind, x, txt):
        if kind == "flux_double":
            return x, txt
        if kind == "qwen":
            return txt, x
        return x

    def _with_residual(self, kind, x, txt, residual, txt_len):
        if kind == "flux_single" and txt_len:
            out = x.clone()
            out[:, txt_len:] += residual
            return out
        return self._identity(kind, x + residual, txt)

    def _signal(self, blk, kind, args, kwargs, x):
        """TeaCache's signal: the timestep-modulated input where the calibration
        defines one, otherwise the first block's input."""
        if self.coeff_key == "flux":
            vec = self._get(blk, args, kwargs, "vec", 2)
            try:
                mod = blk.img_mod(vec)[0]
                return (1 + mod.scale) * blk.img_norm1(x) + mod.shift
            except Exception:
                return x
        if self.coeff_key == "lumina":
            t = self._get(blk, args, kwargs, "adaln_input", 3)
            return t if torch.is_tensor(t) else x
        if self.coeff_key and self.coeff_key.startswith("wan"):
            e = self._get(blk, args, kwargs, "e", 1)
            return e if torch.is_tensor(e) else x
        return x

    # ----------------------------------------------------------- wrapping
    def _wrap(self, blk, kind):
        original = blk.forward
        self.originals[blk] = (original, self._params(original))
        adapter = self

        def forward(*args, **kwargs):
            session = adapter.session_of(adapter.dm)
            call = session.call if session is not None else None
            if call is None:
                return original(*args, **kwargs)
            return adapter._step(session, call, blk, kind, original, args, kwargs)

        blk.forward = forward

    def unwrap(self):
        for blk, (original, _) in self.originals.items():
            if blk.__dict__.get("forward") is not None:
                del blk.forward

    def _step(self, session, call, blk, kind, original, args, kwargs):
        x, txt = self._stream(blk, kind, args, kwargs)
        is_first, is_last = blk is self.first, blk is self.last

        if is_first:
            call["skip"] = False
            call["txt_len"] = txt.shape[1] if (kind == "flux_double" and torch.is_tensor(txt)) else 0
            if not torch.is_tensor(x):
                call.clear()
                return original(*args, **kwargs)
            slot = session.slot((call.get("cou"), tuple(x.shape)))
            call["slot"] = slot
            if session.method == TEACACHE:
                signal = self._signal(blk, kind, args, kwargs, x)
                if session.use_cache(slot, signal, call.get("frac")) and slot.residual.shape == x.shape:
                    call["skip"] = True
                    if is_last:
                        return self._with_residual(kind, x, txt, slot.residual, call["txt_len"])
                    return self._identity(kind, x, txt)
                call["ref"] = x.clone()
                out = original(*args, **kwargs)
            else:
                x_in = x.clone()
                out = original(*args, **kwargs)
                img = self._image_of(kind, out, 0)
                ref = img.clone()
                signal = ref - x_in if ref.shape == x_in.shape else ref
                hit = session.use_cache(slot, signal, call.get("frac"))
                if hit and not is_last and slot.residual.shape == img.shape:
                    call["skip"] = True
                call["ref"] = ref
            if is_last and not call["skip"]:
                self._store(call, kind, out)
            return out

        if "slot" not in call:
            return original(*args, **kwargs)
        if kind == "flux_single" and not call.get("txt_len") and torch.is_tensor(x) and "ref" in call:
            call["txt_len"] = x.shape[1] - call["ref"].shape[1]
        if call["skip"]:
            if is_last:
                return self._with_residual(kind, x, txt, call["slot"].residual, call["txt_len"])
            return self._identity(kind, x, txt)
        out = original(*args, **kwargs)
        if is_last:
            self._store(call, kind, out)
        return out

    def _store(self, call, kind, out):
        img = self._image_of(kind, out, call.get("txt_len", 0))
        ref = call.get("ref")
        if ref is not None and img.shape == ref.shape:
            call["slot"].residual = img - ref
