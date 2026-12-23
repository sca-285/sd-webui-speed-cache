"""Shared state and the skip decisions for the three cache methods.

A Session lives for one sampling pass (txt2img, the Hires pass, img2img). It
keeps one Slot per kind of model call: cond and uncond may be run together or
apart, and each needs its own reference tensors. Progress through the pass
comes from the WebUI's own CFG denoiser (its step / total_steps), so every
sampler, Hires fix and img2img strength are counted the way the WebUI counts
them. No WebUI imports here, so this file can be tested on its own.
"""

from __future__ import annotations

import torch

TEACACHE = "TeaCache"
FBCACHE = "First-Block Cache"
DEEPCACHE = "DeepCache"
METHODS = [TEACACHE, FBCACHE, DEEPCACHE]

UNET_FAMILIES = ("sd1", "sdxl")
FAMILY_NAMES = {
    "sd1": "SD 1.x", "sdxl": "SDXL", "flux": "Flux", "chroma": "Chroma", "qwen": "Qwen-Image",
    "wan": "Wan", "lumina": "Lumina 2", "zimage": "Z-Image", "anima": "Anima", "krea": "Krea",
    "ernie": "ERNIE", "dit": "DiT",
}

# TeaCache polynomial rescaling, from the TeaCache authors' calibration
# (ali-vilab/TeaCache, welltop-cn/ComfyUI-TeaCache). A family without an entry
# uses the plain accumulated change, with thresholds chosen for that.
COEFFICIENTS = {
    "flux": [4.98651651e+02, -2.83781631e+02, 5.58554382e+01, -3.82021401e+00, 2.64230861e-01],
    "lumina": [-8.74643948e+02, 4.66059906e+02, -7.51559762e+01, 5.32836175e+00, -3.27258296e-02],
    # Wan 2.1, "ret mode" (the signal is the timestep projection e0)
    "wan_t2v_1.3b": [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
    "wan_t2v_14b": [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01],
    "wan_i2v_14b": [2.57151496e+05, -3.54229917e+04, 1.40286849e+03, -1.35890334e+01, 1.32517977e-01],
}

PRESET_NAMES = ["Quality", "Balanced", "Fast"]


def presets(method, family, coeff_key=None):
    """{preset: dict(threshold, interval, depth, start, end, max_skips)} for a model family."""
    base = dict(threshold=0.0, interval=3, depth=1, start=0.0, end=1.0)
    out = {}
    if method == DEEPCACHE:
        for name, (interval, depth) in zip(PRESET_NAMES, [(2, 2), (3, 1), (5, 1)]):
            out[name] = {**base, "interval": interval, "depth": depth, "max_skips": 0}
        return out
    if method == TEACACHE:
        if coeff_key == "flux":
            t, start = (0.25, 0.4, 0.6), 0.0
        elif coeff_key == "lumina":
            t, start = (0.25, 0.38, 0.5), 0.2
        elif coeff_key == "wan_t2v_1.3b":
            t, start = (0.1, 0.15, 0.2), 0.1
        elif coeff_key == "wan_t2v_14b":
            t, start = (0.15, 0.2, 0.3), 0.1
        elif coeff_key == "wan_i2v_14b":
            t, start = (0.2, 0.3, 0.4), 0.1
        else:
            t, start = (0.08, 0.15, 0.25), 0.0
    else:
        if family in UNET_FAMILIES:
            t = (0.12, 0.2, 0.3)
        elif family == "wan":
            t = (0.06, 0.1, 0.15)
        else:
            t = (0.08, 0.12, 0.18)
        start = 0.0
    for name, thr, skips in zip(PRESET_NAMES, t, (2, 3, 0)):
        out[name] = {**base, "threshold": thr, "start": start, "max_skips": skips}
    return out


def poly(coefficients, x):
    y = 0.0
    for c in coefficients:
        y = y * x + c
    return y


def rel_l1(a, b):
    """mean|a - b| / mean|b| as a float (NaN-safe)."""
    a = a.float()
    b = b.float()
    d = (a - b).abs().mean() / b.abs().mean().clamp_min(1e-12)
    v = float(d)
    return v if v == v else float("inf")


# transformer_options key another extension sets on a model call Speed Cache must not cache.
BYPASS = "speed_cache_bypass"


class Slot:
    __slots__ = ("signal", "residual", "accum", "run", "last_full", "deep")

    def __init__(self):
        self.signal = None      # previous signal tensor
        self.residual = None    # cached residual of the skipped blocks
        self.accum = 0.0        # TeaCache accumulated change
        self.run = 0            # cache hits in a row
        self.last_full = None   # DeepCache: step of the last full pass
        self.deep = None        # DeepCache: cached deep features


class Session:
    def __init__(self, method, family, *, threshold=0.2, interval=3, depth=1, start=0.0, end=1.0,
                 max_skips=0, coefficients=None, progress=None):
        self.method = method
        self.family = family
        self.threshold = float(threshold)
        self.interval = max(1, int(interval))
        self.depth = max(0, int(depth))
        self.start = float(start)
        self.end = float(end)
        self.max_skips = int(max_skips)
        self.coefficients = coefficients
        self.progress = progress or (lambda: (None, None))
        self.slots = {}
        self.calls = 0
        self.hits = 0
        self._fallback_step = -1
        self._fallback_t = None
        self.call = None        # per-call scratch for the DiT block wrappers
        self._first = {}        # (cond_or_uncond, shape) -> step of its first call

    # -------------------------------------------------------------- progress
    def step(self, timestep=None):
        """(step index, fraction done). Uses the WebUI's CFG denoiser; if that is
        unavailable, counts changes of the timestep."""
        idx, frac = self.progress()
        if idx is not None:
            return idx, frac
        t = None
        if timestep is not None:
            try:
                t = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
            except Exception:
                t = None
        if t is None or t != self._fallback_t:
            self._fallback_step += 1
            self._fallback_t = t
        return self._fallback_step, None

    def in_window(self, frac):
        if frac is None:
            return True
        return self.start <= frac <= self.end + 1e-9

    def claim(self, key, timestep=None, transformer_options=None):
        """True when this model call may use the cache; False for an extra pass.

        Guidance extensions (PAG, SEG, TPG, SAG, ...) call the model again in the
        same step for the same cond, with the same input and shape. Served from
        the cache, that pass would return the main pass's result and the
        guidance would do nothing. So only the first call per
        (cond_or_uncond, shape) in a step may read or update the cache; any
        further call runs the full model and leaves the cache untouched, as does
        a call whose transformer_options carry a true `speed_cache_bypass`."""
        if isinstance(transformer_options, dict) and transformer_options.get(BYPASS):
            return False
        step_idx, _ = self.step(timestep)
        if self._first.get(key) == step_idx:
            return False
        self._first[key] = step_idx
        return True

    def slot(self, key):
        s = self.slots.get(key)
        if s is None:
            s = self.slots[key] = Slot()
        return s

    # -------------------------------------------------------------- decisions
    def use_cache(self, slot, signal, frac):
        """TeaCache / First-Block Cache: True when this call may reuse the residual.

        TeaCache accumulates the (rescaled) relative change of its signal since
        the last full pass; First-Block Cache compares the first block's
        residual with the one from the last full pass."""
        self.calls += 1
        signal = signal.detach().clone()   # the host may later add to it in place
        ok_shape = slot.signal is not None and slot.signal.shape == signal.shape
        change = rel_l1(signal, slot.signal) if ok_shape else None
        hit = False
        if self.method == TEACACHE:
            slot.signal = signal
            if change is not None and slot.residual is not None and self.in_window(frac):
                d = abs(poly(self.coefficients, change)) if self.coefficients else change
                slot.accum += d
                hit = slot.accum < self.threshold
            if not hit:
                slot.accum = 0.0
        else:
            if change is not None and slot.residual is not None and self.in_window(frac):
                hit = change < self.threshold
            if not hit:
                slot.signal = signal
        if hit and self.max_skips > 0 and slot.run >= self.max_skips:
            hit = False
            if self.method == TEACACHE:
                slot.accum = 0.0
            else:
                slot.signal = signal
        slot.run = slot.run + 1 if hit else 0
        if hit:
            self.hits += 1
        return hit

    def deep_hit(self, slot, step_idx, frac):
        """DeepCache: True when this step reuses the deep features."""
        self.calls += 1
        hit = (slot.deep is not None and slot.last_full is not None and self.in_window(frac)
               and 0 <= step_idx - slot.last_full < self.interval)
        if hit:
            self.hits += 1
        return hit

    def summary(self):
        if not self.calls:
            return None
        name = FAMILY_NAMES.get(self.family, self.family)
        speed = self.calls / max(1, self.calls - self.hits)
        return (f"{self.method} on {name}: {self.hits} of {self.calls} model passes "
                f"reused from cache (about {speed:.2f}x fewer full passes).")
