"""Attach the cache to the loaded model for one sampling pass.

The wrappers are installed once per model object and stay; they do nothing
unless a Session for that model is active, so switching the extension off (or
another job) costs one attribute check per call.
"""

from __future__ import annotations

import importlib.util
import inspect

from . import dit, unet
from .core import DEEPCACHE, FAMILY_NAMES, UNET_FAMILIES, Session

_active = None


def _has(name):
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def comfy_backend():
    """True on reForge with the vendored ComfyUI backend (Gradio 6 era): `comfy.*`
    replaces `ldm_patched.*` and there is no `backend` package."""
    return _has("comfy.ldm") and _has("modules_forge") and not _has("backend")


def host():
    # reForge (new): vendored ComfyUI in comfy/, no ldm_patched, no backend.
    # reForge (old): ldm_patched. Checked before backend, which Forge and Neo have.
    if comfy_backend() or _has("ldm_patched"):
        return "reforge"
    if _has("backend.nn.wan"):
        return "neo"
    return "forge"


# Families each WebUI is offered for.
ALLOWED = {
    "forge": {"sd1", "sdxl"},
    "reforge": {"sd1", "sdxl", "flux"},
    "neo": {"sd1", "sdxl", "flux", "chroma", "qwen", "wan", "lumina", "zimage", "anima", "krea", "ernie", "dit"},
}


def session_of(model):
    s = _active
    return s if s is not None and s.model is model else None


def diffusion_model(sd_model):
    try:
        return sd_model.forge_objects.unet.model.diffusion_model
    except Exception:
        return None


def describe(sd_model):
    """(family or None, coefficient key or None, reason it is unsupported or None)."""
    dm = diffusion_model(sd_model)
    if dm is None:
        return None, None, "no model loaded"
    fam = dit.family_of(dm)
    if fam is None:
        return None, None, f"{type(dm).__name__} is not a supported model"
    if fam not in ALLOWED[host()]:
        return fam, None, f"{FAMILY_NAMES.get(fam, fam)} is not supported on this WebUI"
    key = dit.coefficients_for(dm, fam)[0] if fam not in UNET_FAMILIES else None
    return fam, key, None


def _outer(dm):
    """Wrap a DiT's forward to tell its blocks which call is running."""
    original = dm.forward
    try:
        names = list(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        names = []

    def arg(args, kwargs, *wanted):
        for w in wanted:
            if w in kwargs:
                return kwargs[w]
            if w in names and names.index(w) < len(args):
                return args[names.index(w)]
        return None

    def forward(*args, **kwargs):
        s = session_of(dm)
        if s is None:
            return original(*args, **kwargs)
        to = arg(args, kwargs, "transformer_options")
        t = arg(args, kwargs, "timestep", "timesteps", "t")
        if t is None and len(args) > 1:
            t = args[1]
        cou = to.get("cond_or_uncond") if isinstance(to, dict) else None
        x = arg(args, kwargs, "x", "hidden_states", "img")
        if x is None and args:
            x = args[0]
        shape = tuple(x.shape) if hasattr(x, "shape") else None
        if not s.claim((tuple(cou) if cou else None, shape), t, to):
            previous = s.call
            s.call = None       # extra pass: the block wrappers pass through
            try:
                return original(*args, **kwargs)
            finally:
                s.call = previous
        _, frac = s.step(t)
        previous = s.call
        s.call = {"cou": tuple(cou) if cou else None, "frac": frac}
        try:
            return original(*args, **kwargs)
        finally:
            s.call = previous

    dm.forward = forward


def _install(dm, fam):
    # Kept on the model itself, so nothing here holds a model after it is unloaded.
    if "_speed_cache" in dm.__dict__:
        return dm.__dict__["_speed_cache"]
    adapter = None
    if fam in UNET_FAMILIES:
        if host() == "reforge":
            dm._forward = unet.make_forward(dm, dm._forward, session_of, reforge=True)
        else:
            dm.forward = unet.make_forward(dm, dm.forward, session_of, reforge=False)
    else:
        adapter = dit.Adapter(dm, fam, session_of)
        _outer(dm)
    dm.__dict__["_speed_cache"] = adapter
    return adapter


def start(p, settings):
    """Begin a session for this sampling pass. Returns a console note or None."""
    global _active
    fam, _, reason = describe(p.sd_model)
    if reason:
        return f"skipped: {reason}."
    method = settings["method"]
    if method == DEEPCACHE and fam not in UNET_FAMILIES:
        return f"skipped: DeepCache works with SD 1.x and SDXL only, not {FAMILY_NAMES.get(fam, fam)}."
    dm = diffusion_model(p.sd_model)
    try:
        adapter = _install(dm, fam)
    except dit.Unsupported as e:
        return f"skipped: {e}."
    coefficients = adapter.coefficients if adapter is not None else None

    def progress():
        den = getattr(getattr(p, "sampler", None), "model_wrap_cfg", None)
        total = getattr(den, "total_steps", None)
        step = getattr(den, "step", None)
        if not total or step is None:
            return None, None
        return step, step / total

    s = Session(method, fam, threshold=settings["threshold"], interval=settings["interval"],
                depth=settings["depth"], start=settings["start"], end=settings["end"],
                max_skips=settings["max_skips"], coefficients=coefficients, progress=progress)
    s.model = dm
    _active = s
    return None


def stop():
    """End the session; returns its summary line or None."""
    global _active
    s, _active = _active, None
    if s is None:
        return None
    s.slots.clear()
    return s.summary()
