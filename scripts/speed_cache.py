"""Speed Cache: TeaCache, First-Block Cache and DeepCache for Forge, reForge and Neo.

Skips part of the model on steps where its result barely changes and reuses
what it computed before. The methods are in lib_speedcache; this file is the
panel, PNG info and X/Y/Z plot support.
"""

import os
import sys
import traceback

import gradio as gr
from modules import script_callbacks, scripts
from modules.ui_components import InputAccordion

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.insert(0, EXTENSION_ROOT)

from lib_speedcache import install  # noqa: E402
from lib_speedcache.core import (DEEPCACHE, FAMILY_NAMES, FBCACHE, METHODS, PRESET_NAMES,  # noqa: E402
                                 TEACACHE, UNET_FAMILIES, presets)

TAG = "[Speed Cache]"
ARGS = ["method", "threshold", "interval", "depth", "start", "end", "max_skips"]
KEY_METHOD = "Speed cache"
KEYS = {"threshold": "Speed cache threshold", "interval": "Speed cache interval",
        "depth": "Speed cache depth", "start": "Speed cache start", "end": "Speed cache end",
        "max_skips": "Speed cache max skips"}
DEFAULTS = {"method": FBCACHE, "threshold": 0.12, "interval": 3, "depth": 1, "start": 0,
            "end": 100, "max_skips": 3}
USED = {TEACACHE: ["threshold", "start", "end", "max_skips"],
        FBCACHE: ["threshold", "start", "end", "max_skips"],
        DEEPCACHE: ["interval", "depth", "start", "end"]}

SUPPORT = {
    "forge": "SD 1.x and SDXL.",
    "reforge": "SD 1.x, SDXL and Flux (Flux: TeaCache and First-Block Cache).",
    "neo": "SD 1.x and SDXL: all three. Flux, Chroma, Qwen-Image, Wan, Lumina 2, Z-Image, Anima, Krea, ERNIE: "
           "TeaCache and First-Block Cache.",
}


def resolve(p, enabled, values):
    """UI values overridden by X/Y/Z (p.speed_cache_*)."""
    v = {n: getattr(p, f"speed_cache_{n}", values[n]) for n in ARGS}
    method = v["method"]
    if method == "Off":
        return False, v
    return bool(getattr(p, "speed_cache_enabled", enabled)), v


def settings_of(v):
    return {"method": v["method"], "threshold": float(v["threshold"]), "interval": int(v["interval"]),
            "depth": int(v["depth"]), "start": float(v["start"]) / 100.0, "end": float(v["end"]) / 100.0,
            "max_skips": int(v["max_skips"])}


def infotext(v):
    out = {KEY_METHOD: v["method"]}
    for n in USED.get(v["method"], []):
        out[KEYS[n]] = v[n]
    return out


def paste_value(name):
    def get(params):
        if KEY_METHOD not in params:
            return None
        if name == "method":
            return params[KEY_METHOD] if params[KEY_METHOD] in METHODS else None
        return params.get(KEYS[name], DEFAULTS[name])
    return get


def fill_preset(method, name):
    """Slider values for a preset, for the model that is loaded now."""
    from modules import sd_models
    # model_data, not shared.sd_model: reading that can start loading a checkpoint.
    fam, key, reason = install.describe(getattr(sd_models.model_data, "sd_model", None))
    note = ""
    if reason == "no model loaded":
        fam = "sdxl"
        note = " (no model loaded yet: SDXL values; click again after the first image for your model)"
    elif reason:
        fam = "sdxl"
        note = f" ({reason}; SDXL values)"
    elif method == DEEPCACHE and fam not in UNET_FAMILIES:
        note = " (DeepCache needs SD 1.x or SDXL; it will be skipped for this model)"
    v = presets(method, fam, key)[name]
    where = FAMILY_NAMES.get(fam, fam)
    calib = " with its calibrated rescaling" if key and method == TEACACHE else ""
    status = f"*{name} for {method} on {where}{calib}{note}.*"
    return (v["threshold"], v["interval"], v["depth"], round(v["start"] * 100), round(v["end"] * 100),
            v["max_skips"], status)


class Script(scripts.Script):
    sorting_priority = 6

    def title(self):
        return "Speed Cache"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"

        def eid(name):
            return f"speed_cache_{name}_{tab}"

        with InputAccordion(False, label="Speed Cache (TeaCache / First-Block / DeepCache)",
                            elem_id=f"speed_cache_{tab}") as enabled:
            gr.Markdown("*Skips work on steps where the model's result barely changes. Pick a method, then a "
                        f"preset. Works with: {SUPPORT[install.host()]}*", elem_classes=["speed-cache-hint"])
            method = gr.Dropdown(METHODS, value=DEFAULTS["method"], label="Method", elem_id=eid("method"),
                                 info="First-Block Cache: safe start. TeaCache: fastest on Flux, Wan, Lumina. "
                                      "DeepCache: SD 1.x / SDXL only.")
            with gr.Row(elem_classes=["speed-cache-presets"]):
                buttons = [gr.Button(n, elem_id=eid(f"preset_{n.lower()}")) for n in PRESET_NAMES]
            status = gr.Markdown("*Presets fill the values below for the model that is loaded.*",
                                 elem_classes=["speed-cache-hint"])
            threshold = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=DEFAULTS["threshold"],
                                  label="Threshold", elem_id=eid("threshold"),
                                  info="TeaCache and First-Block Cache. Higher = faster, lower = closer to the "
                                       "uncached image.")
            interval = gr.Slider(minimum=1, maximum=10, step=1, value=DEFAULTS["interval"],
                                 label="Cache interval", elem_id=eid("interval"),
                                 info="DeepCache. One full pass every N steps; 1 = off.")
            depth = gr.Slider(minimum=0, maximum=8, step=1, value=DEFAULTS["depth"],
                              label="Cache depth", elem_id=eid("depth"),
                              info="DeepCache. Blocks kept live at each end. Higher = closer to the uncached "
                                   "image, less speed.")
            start = gr.Slider(minimum=0, maximum=100, step=1, value=DEFAULTS["start"],
                              label="Start at (% of steps)", elem_id=eid("start"),
                              info="No caching before this point. Raise it if the layout changes.")
            end = gr.Slider(minimum=0, maximum=100, step=1, value=DEFAULTS["end"],
                            label="End at (% of steps)", elem_id=eid("end"),
                            info="No caching after this point. Lower it (90) if fine detail gets soft.")
            max_skips = gr.Slider(minimum=0, maximum=10, step=1, value=DEFAULTS["max_skips"],
                                  label="Max cached steps in a row", elem_id=eid("max_skips"),
                                  info="TeaCache and First-Block Cache. 0 = no limit.")

        values = [threshold, interval, depth, start, end, max_skips, status]
        for b, name in zip(buttons, PRESET_NAMES):
            b.click(lambda m, name=name: fill_preset(m, name), [method], values, show_progress=False)
            b.do_not_save_to_config = True
        # A new method starts from its Balanced preset (user choice only, not on paste).
        method.select(lambda m: fill_preset(m, "Balanced"), [method], values, show_progress=False)

        comps = dict(method=method, threshold=threshold, interval=interval, depth=depth, start=start,
                     end=end, max_skips=max_skips)
        self.infotext_fields = [(enabled, lambda d: d.get(KEY_METHOD) in METHODS)]
        self.infotext_fields += [(comps[n], paste_value(n)) for n in ARGS]
        self.paste_field_names = [KEY_METHOD] + list(KEYS.values())
        return [enabled] + [comps[n] for n in ARGS]

    def process(self, p, *args, **kwargs):
        # A job that failed or was interrupted may have left a session behind.
        install.stop()

    def process_before_every_sampling(self, p, enabled, *values, **kwargs):
        summary = install.stop()
        if summary:
            print(f"{TAG} {summary}")
        enabled, v = resolve(p, enabled, dict(zip(ARGS, values)))
        if not enabled:
            return
        try:
            note = install.start(p, settings_of(v))
        except Exception as exc:
            traceback.print_exc()
            print(f"{TAG} could not attach to the model, skipped: {exc}")
            return
        if note:
            print(f"{TAG} {note}")
            return
        p.extra_generation_params.update(infotext(v))

    def postprocess(self, p, processed, *args, **kwargs):
        summary = install.stop()
        if summary:
            print(f"{TAG} {summary}")


# ------------------------------------------------------------------ X/Y/Z plot

def make_axis_options():
    xyz = next(x for x in scripts.scripts_data
               if x.script_class.__module__ in ("xyz_grid.py", "scripts.xyz_grid")).module
    if any(x.label.startswith(TAG) for x in xyz.axis_options):
        return

    def apply_method(p, x, xs):
        p.speed_cache_method = x
        p.speed_cache_enabled = x != "Off"

    def confirm_method(p, xs):
        for x in xs:
            if x not in METHODS + ["Off"]:
                raise RuntimeError(f"Unknown Speed Cache method: {x}")

    def field(name):
        def apply(p, x, xs):
            setattr(p, name, x)
            p.speed_cache_enabled = True
        return apply

    xyz.axis_options.extend([
        xyz.AxisOption(f"{TAG} Method", str, apply_method, confirm=confirm_method,
                       choices=lambda: ["Off"] + METHODS),
        xyz.AxisOption(f"{TAG} Threshold", float, field("speed_cache_threshold")),
        xyz.AxisOption(f"{TAG} Cache interval", int, field("speed_cache_interval")),
        xyz.AxisOption(f"{TAG} Cache depth", int, field("speed_cache_depth")),
        xyz.AxisOption(f"{TAG} Start at %", float, field("speed_cache_start")),
        xyz.AxisOption(f"{TAG} End at %", float, field("speed_cache_end")),
    ])


def _before_ui():
    try:
        make_axis_options()
    except Exception as exc:
        traceback.print_exc()
        print(f"{TAG} X/Y/Z plot support not added: {exc}")


script_callbacks.on_before_ui(_before_ui)
