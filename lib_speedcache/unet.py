"""SD 1.x / SDXL UNet forward with the three cache methods.

The same forward as Forge / Neo (backend/nn/unet.py) and reForge
(openaimodel.UNetModel._forward, in ldm_patched on old reForge and in the
vendored comfy/ on the Gradio 6 reForge): block modifiers, input/output block patches,
ControlNet, the group-norm wrapper and reForge's video arguments are all kept.
The host's own helpers (apply_control, timestep_embedding and, on reForge,
forward_timestep_embed) are taken from the module that defines the model, so
the host's behaviour is reused rather than copied.

Where each method cuts in (N input blocks, N output blocks, output block
N-1-j takes input block j's skip):

  TeaCache          runs input block 0 (the input conv); its output is the
                    signal. A hit adds the cached residual and goes straight to
                    the output layer.
  First-Block Cache runs input blocks 0 and 1 (Comfy-WaveSpeed's choice); the
                    signal is block 1's residual. A hit adds the cached
                    residual to block 1's output.
  DeepCache         a full pass keeps the features entering output block
                    N-1-depth; a cached pass runs input blocks 0..depth, takes
                    those features and runs output blocks N-1-depth..N-1.
"""

from __future__ import annotations

import sys

import torch

from .core import DEEPCACHE, FBCACHE, TEACACHE


def _host(model):
    return sys.modules[type(model).__module__]


def _discard_control(control, name, n):
    """Drop the ControlNet entries of `n` skipped blocks, as apply_control would."""
    if control is None or name not in control:
        return
    for _ in range(n):
        if len(control[name]) == 0:
            return
        control[name].pop()


def make_forward(model, original, session_of, reforge):
    host = _host(model)
    apply_control = host.apply_control
    timestep_embedding = host.timestep_embedding
    fte = getattr(host, "forward_timestep_embed", None) if reforge else None

    def forward(x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        session = session_of(model)
        cou = transformer_options.get("cond_or_uncond")
        if session is None or not session.claim((tuple(cou) if cou else None, tuple(x.shape)), timesteps,
                                                transformer_options):
            return original(x, timesteps, context, y, control, transformer_options, **kwargs)
        return _cached(session, x, timesteps, context, y, control, transformer_options, kwargs)

    def _cached(session, x, timesteps, context, y, control, to, kwargs):
        to["original_shape"] = list(x.shape)
        to["transformer_index"] = 0
        patches = to.get("patches", {})
        modifiers = to.get("block_modifiers", [])
        video = dict(time_context=kwargs.get("time_context", None),
                     num_video_frames=kwargs.get("num_video_frames", getattr(model, "default_num_video_frames", None)),
                     image_only_indicator=kwargs.get("image_only_indicator", None))

        def run(module, h, emb, output_shape=None):
            if fte is not None:
                return fte(module, h, emb, context, to, output_shape, **video)
            if output_shape is None:
                return module(h, emb, context, to)
            return module(h, emb, context, to, output_shape)

        def modify(h, when):
            for m in modifiers:
                h = m(h, when, to)
            return h

        def input_block(i, h, emb, hs):
            to["block"] = ("input", i)
            h = modify(h, "before")
            h = run(model.input_blocks[i], h, emb)
            h = apply_control(h, control, "input")
            h = modify(h, "after")
            for p in patches.get("input_block_patch", []):
                h = p(h, to)
            hs.append(h)
            for p in patches.get("input_block_patch_after_skip", []):
                h = p(h, to)
            return h

        def output_block(i, h, emb, hs):
            to["block"] = ("output", i)
            hsp = hs.pop()
            hsp = apply_control(hsp, control, "output")
            for p in patches.get("output_block_patch", []):
                h, hsp = p(h, hsp, to)
            if hsp is not None:   # ComfyUI patches may drop the skip
                h = torch.cat([h, hsp], dim=1)
            del hsp
            output_shape = hs[-1].shape if len(hs) > 0 else None
            h = modify(h, "before")
            h = run(model.output_blocks[i], h, emb, output_shape)
            return modify(h, "after")

        def middle(h, emb):
            to["block"] = ("middle", 0)
            h = modify(h, "before")
            if model.middle_block is not None:
                h = run(model.middle_block, h, emb)
            h = apply_control(h, control, "middle")
            for p in patches.get("middle_block_after_patch", []):   # ComfyUI (new reForge)
                h = p({"h": h, "x": x, "emb": emb, "context": context, "y": y,
                       "timesteps": timesteps, "transformer_options": to})["h"]
            return modify(h, "after")

        def finish(h):
            to["block"] = ("last", 0)
            h = modify(h, "before")
            if reforge:
                h = h.type(x.dtype)
                if getattr(model, "predict_codebook_ids", False):
                    return model.id_predictor(h)
                return model.out(h)
            if "group_norm_wrapper" in to:
                h = to["group_norm_wrapper"](model.out[0], h, to)
                h = model.out[1:](h)
            else:
                h = model.out(h)
            h = modify(h, "after")
            return h.type(x.dtype)

        t_emb = timestep_embedding(timesteps, model.model_channels, repeat_only=False).to(x.dtype)
        emb = model.time_embed(t_emb)
        for p in patches.get("emb_patch", []):
            emb = p(emb, model.model_channels, to)
        if model.num_classes is not None:
            emb = emb + model.label_emb(y)

        n_in, n_out = len(model.input_blocks), len(model.output_blocks)
        cou = to.get("cond_or_uncond")
        slot = session.slot((tuple(cou) if cou else None, tuple(x.shape)))
        step_idx, frac = session.step(timesteps)
        hs = []
        h = x

        if session.method == DEEPCACHE:
            depth = min(session.depth, n_in - 2)
            if session.deep_hit(slot, step_idx, frac) and slot.deep.shape[0] == x.shape[0]:
                for i in range(depth + 1):
                    h = input_block(i, h, emb, hs)
                _discard_control(control, "output", n_out - 1 - depth)
                h = slot.deep
                for i in range(n_out - 1 - depth, n_out):
                    h = output_block(i, h, emb, hs)
                return finish(h)
            for i in range(n_in):
                h = input_block(i, h, emb, hs)
            h = middle(h, emb)
            keep = n_out - 1 - depth
            for i in range(n_out):
                if i == keep:
                    slot.deep = h
                h = output_block(i, h, emb, hs)
            slot.last_full = step_idx
            return finish(h)

        first = 0 if session.method == TEACACHE else 1
        for i in range(first + 1):
            h_before = h
            h = input_block(i, h, emb, hs)
        if session.method == TEACACHE:
            signal = h
        else:
            signal = h - h_before if h.shape == h_before.shape else h
        if session.use_cache(slot, signal, frac):
            return finish(h + slot.residual)
        h_ref = h if control is None else h.clone()   # ControlNet adds to skips in place
        for i in range(first + 1, n_in):
            h = input_block(i, h, emb, hs)
        h = middle(h, emb)
        for i in range(n_out):
            h = output_block(i, h, emb, hs)
        slot.residual = h - h_ref
        return finish(h)

    return forward


def check_mode(method):
    return method in (TEACACHE, FBCACHE, DEEPCACHE)
