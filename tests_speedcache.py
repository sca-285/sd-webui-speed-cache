"""Checks for Speed Cache with each WebUI's real model code (tiny random weights).

    python tests_speedcache.py <path to forge | reforge (ldm_patched or comfy) | neo>

No GPU, checkpoint or download needed. For every model the host offers:

  * with no session the model's output is unchanged;
  * with caching that never fires (threshold 0, interval 1) the output equals
    the uncached model exactly, step after step;
  * the same input twice: the second call comes from the cache and still
    equals the full output (the cached residual / features are exact);
  * cond and uncond called apart keep separate caches;
  * a changing input with a loose threshold skips some calls and stays finite.
"""

import os
import sys

import torch

HOST = os.path.abspath(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, HOST)
os.chdir(HOST)
for pk in ("modules_forge/packages", "packages_3rdparty"):
    if os.path.isdir(os.path.join(HOST, pk)):
        sys.path.insert(1, os.path.join(HOST, pk))
LDM = os.path.isdir(os.path.join(HOST, "ldm_patched"))                                  # old reForge
COMFY = not LDM and os.path.isdir(os.path.join(HOST, "comfy", "ldm"))                     # Gradio 6 reForge
sys.argv = [sys.argv[0]] + (["--always-cpu"] if LDM else [] if COMFY else ["--cpu", "--always-cpu"])

if LDM:
    from ldm_patched.modules import args_parser  # reForge reads its device flags here
    args_parser.args.always_cpu = True
if COMFY:
    from comfy.cli_args import args as comfy_args  # parsed with [] unless the WebUI enables parsing
    comfy_args.cpu = True

from lib_speedcache import install  # noqa: E402
from lib_speedcache.core import DEEPCACHE, FBCACHE, TEACACHE, Session  # noqa: E402

torch.manual_seed(0)
FAILS = []


def ok(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        FAILS.append(name)


def init(model):
    g = torch.Generator().manual_seed(1)
    for p in model.parameters():
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g) * (0.02 if p.ndim > 1 else 0.01))
    return model.eval()


STEP = [0]


def run(dm, *a, **k):
    """One sampling step: the WebUI's step counter moves, then the model is called."""
    STEP[0] += 1
    return dm(*a, **k)


def activate(dm, fam, method, **kw):
    install._install(dm, fam)
    adapter = dm.__dict__.get("_speed_cache")
    s = Session(method, fam, coefficients=adapter.coefficients if adapter else None,
                progress=lambda: (STEP[0], None), **kw)
    s.model = dm
    install._active = s
    return s


def check(name, dm, fam, make_inputs, methods, steps=4):
    """make_inputs(step, batch_kind) -> (args, kwargs)."""
    with torch.no_grad():
        base = [run(dm, *a, **k).clone() for a, k in (make_inputs(i, "both") for i in range(steps))]
        install._install(dm, fam)
        install._active = None
        same = [run(dm, *a, **k) for a, k in (make_inputs(i, "both") for i in range(steps))]
        ok(f"{name}: unchanged with no session", all(torch.equal(a, b) for a, b in zip(base, same)))
        for m in methods:
            never = dict(threshold=0.0) if m != DEEPCACHE else dict(interval=1)
            s = activate(dm, fam, m, **never)
            outs = [run(dm, *a, **k) for a, k in (make_inputs(i, "both") for i in range(steps))]
            err = max(float((a - b).abs().max()) for a, b in zip(base, outs))
            ok(f"{name} {m}: never-cache pass equals the model (max diff {err:.2e})", err < 1e-5 and s.hits == 0)

            loose = dict(threshold=10.0) if m != DEEPCACHE else dict(interval=5, depth=1)
            s = activate(dm, fam, m, **loose)
            a, k = make_inputs(0, "both")
            first = run(dm, *a, **k).clone()
            second = run(dm, *a, **k)
            err = float((first - second).abs().max())
            ok(f"{name} {m}: repeat call from cache equals full pass (hits {s.hits}, diff {err:.2e})",
               s.hits == 1 and err < 1e-4)

            s = activate(dm, fam, m, **loose)
            for kind in ("cond", "uncond", "cond", "uncond"):
                a, k = make_inputs(0, kind)
                run(dm, *a, **k)
            ok(f"{name} {m}: cond and uncond cached apart (slots {len(s.slots)}, hits {s.hits})",
               len(s.slots) == 2 and s.hits == 2)

            s = activate(dm, fam, m, **(dict(threshold=0.5) if m != DEEPCACHE else dict(interval=3, depth=1)))
            outs = [run(dm, *a, **k) for a, k in (make_inputs(i, "both") for i in range(steps * 2))]
            ok(f"{name} {m}: changing input, some calls cached, finite (hits {s.hits}/{s.calls})",
               0 < s.hits < s.calls and all(torch.isfinite(o).all() for o in outs))

            # An extra pass in the same step (PAG, SEG, ...: same cond, same input and shape)
            # must run the full model, not come back from the main pass's cache.
            for cou_kind in ("cond", "both"):
                s = activate(dm, fam, m, **loose)
                a, k = make_inputs(0, cou_kind)
                run(dm, *a, **k)
                a, k = make_inputs(1, cou_kind)
                run(dm, *a, **k)
                a2, k2 = make_inputs(1, cou_kind)
                hits = s.hits
                k2["transformer_options"] = dict(k2["transformer_options"], extra="pag")
                install._active = None
                want = dm(*a2, **k2).clone()
                install._active = s
                got = dm(*a2, **k2)
                err = float((got - want).abs().max())
                ok(f"{name} {m}: extra pass in the same step ({cou_kind}) runs the model ({err:.1e}), "
                   f"not the cache (hits {hits} -> {s.hits})", err < 1e-5 and s.hits == hits)

            s = activate(dm, fam, m, **loose)
            a, k = make_inputs(0, "cond")
            run(dm, *a, **k)
            a, k = make_inputs(0, "cond")
            k["transformer_options"] = dict(k["transformer_options"], speed_cache_bypass=True)
            run(dm, *a, **k)
            ok(f"{name} {m}: speed_cache_bypass call is not cached (hits {s.hits})", s.hits == 0)
        install._active = None


def batch(kind, x, *rest):
    if kind == "both":
        return (torch.cat([x, x * 0.9]),) + tuple(torch.cat([r, r]) if torch.is_tensor(r) else r for r in rest), [0, 1]
    n = 0 if kind == "cond" else 1
    return (x * (1 if n == 0 else 0.9),) + rest, [n]


# ------------------------------------------------------------------ UNets

def unet_models():
    h = install.host()
    common = dict(in_channels=4, model_channels=32, out_channels=4, num_res_blocks=2, num_head_channels=8,
                  use_spatial_transformer=True, context_dim=16, transformer_depth_middle=1)
    sd1 = dict(common, channel_mult=(1, 2, 4, 4), transformer_depth=[1, 1, 1, 1, 1, 1, 0, 0],
               transformer_depth_output=[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    sdxl = dict(common, channel_mult=(1, 2, 4), transformer_depth=[0, 0, 1, 1, 1, 1],
                transformer_depth_output=[0, 0, 0, 1, 1, 1, 1, 1, 1], use_linear_in_transformer=True,
                num_classes="sequential", adm_in_channels=24)
    if h == "reforge" and COMFY:
        from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
        from comfy import ops
        mk = lambda c: UNetModel(image_size=32, operations=ops.manual_cast, **c)  # noqa: E731
    elif h == "reforge":
        from ldm_patched.ldm.modules.diffusionmodules.openaimodel import UNetModel
        from ldm_patched.modules import ops
        mk = lambda c: UNetModel(image_size=32, operations=ops.manual_cast, **c)  # noqa: E731
    else:
        from backend.nn.unet import IntegratedUNet2DConditionModel as UNet
        mk = lambda c: UNet(**c)  # noqa: E731
    return [("sd1", init(mk(sd1)), None), ("sdxl", init(mk(sdxl)), 24)]


BUILT = {}
for fam, dm, adm in (unet_models() if not os.environ.get("ONLY_DIT") else []):
    BUILT[fam] = dm
    ctx = torch.randn(1, 8, 16)
    yv = torch.randn(1, adm) if adm else None
    x0 = torch.randn(1, 4, 16, 16)

    def make(i, kind, x0=x0, ctx=ctx, yv=yv):
        x = x0 * (1 - 0.1 * i)
        t = torch.tensor([900.0 - 100 * i])
        (xb, cb, tb), cou = batch(kind, x, ctx, t)
        kw = dict(context=cb, transformer_options={"cond_or_uncond": cou})
        if yv is not None:
            kw["y"] = yv.repeat(xb.shape[0], 1)
        return (xb, tb), kw

    check(f"{install.host()} {fam}", dm, fam, make, [TEACACHE, FBCACHE, DEEPCACHE])

    # ControlNet: the host pops one control tensor per block; skipped blocks must
    # not shift the rest. Shapes come from a plain pass.
    shapes = []
    hooks = [b[-1].register_forward_hook(lambda m, i, o: shapes.append(o.shape)) for b in dm.input_blocks]
    install._active = None
    with torch.no_grad():
        (xa, ta), ka = make(0, "both")
        dm(xa, ta, **ka)
    for hk in hooks:
        hk.remove()
    g = torch.Generator().manual_seed(3)
    ctrl_in = [torch.randn(s, generator=g) * 0.1 for s in shapes]
    ctrl_mid = torch.randn(shapes[-1], generator=g) * 0.1

    def with_control(i, kind="both", make=make):
        (x, tt), kw = make(i, kind)
        kw["control"] = {"input": [c.clone() for c in reversed(ctrl_in)], "middle": [ctrl_mid.clone()],
                         "output": [c.clone() for c in ctrl_in]}
        return (x, tt), kw

    with torch.no_grad():
        install._active = None
        base = [dm(*a, **k) for a, k in (with_control(i) for i in range(4))]
        for m in (TEACACHE, FBCACHE, DEEPCACHE):
            activate(dm, fam, m, **(dict(threshold=0.0) if m != DEEPCACHE else dict(interval=1)))
            outs = [run(dm, *a, **k) for a, k in (with_control(i) for i in range(4))]
            err = max(float((a - b).abs().max()) for a, b in zip(base, outs))
            s = activate(dm, fam, m, **(dict(threshold=10.0) if m != DEEPCACHE else dict(interval=5, depth=2)))
            a, k = with_control(0)
            first = run(dm, *a, **k).clone()
            a, k = with_control(0)
            second = run(dm, *a, **k)
            err2 = float((first - second).abs().max())
            ok(f"{install.host()} {fam} {m} with ControlNet: exact when not caching ({err:.1e}), "
               f"repeat from cache exact ({err2:.1e}, hits {s.hits})", err < 1e-5 and err2 < 1e-4 and s.hits == 1)
        install._active = None


# ------------------------------------------------------------------ DiTs

def dit_models():
    """[(family, model, make(i, kind))] for the host's transformer models."""
    h = install.host()
    out = []

    def image_model(fam, dm, shape, ctx_shape, t_scale=1.0, extra=None):
        x0 = torch.randn(1, *shape)
        c0 = torch.randn(1, *ctx_shape)

        def make(i, kind):
            x = x0 * (1 - 0.1 * i)
            t = torch.tensor([t_scale * (0.9 - 0.1 * i)])
            (xb, cb, tb), cou = batch(kind, x, c0, t)
            kw = dict(transformer_options={"cond_or_uncond": cou})
            for k, v in (extra or {}).items():
                kw[k] = v(xb.shape[0]) if callable(v) else v
            return (xb, tb, cb), kw
        out.append((fam, init(dm), make))

    if h == "reforge":
        if COMFY:
            from comfy.ldm.flux.model import Flux
            from comfy import ops
            more = dict(txt_ids_dims=[])
        else:
            from ldm_patched.ldm.flux.model import Flux
            from ldm_patched.modules import ops
            more = {}
        dm = Flux(in_channels=16, out_channels=16, vec_in_dim=8, context_in_dim=12, hidden_size=32, mlp_ratio=2.0,
                  num_heads=2, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6], theta=10000, patch_size=2,
                  qkv_bias=True, guidance_embed=True, operations=ops.manual_cast, **more)
        image_model("flux", dm, (16, 8, 8), (6, 12),
                    extra={"y": lambda b: torch.zeros(b, 8), "guidance": lambda b: torch.full((b,), 3.5)})
        return out
    if h != "neo":
        return out

    from backend.nn import flux, chroma, qwen, wan, lumina, krea, anima
    try:
        from backend.nn import ernie
    except ImportError:   # removed from newer Neo
        ernie = None
    real = image_model

    def image_model(fam, build, *a, **k):  # noqa: F811
        dm = build()
        for m in dm.modules():       # what Neo's loader gives every layer
            for attr in ("weight_function", "bias_function"):
                if attr not in m.__dict__:
                    setattr(m, attr, [])
            if isinstance(m, torch.nn.RMSNorm) and not hasattr(m, "bias"):
                m.bias = None
        real(fam, dm, *a, **k)

    dm = lambda: flux.IntegratedFluxTransformer2DModel(  # noqa: E731
        in_channels=16, out_channels=16, vec_in_dim=8, context_in_dim=12, hidden_size=32, mlp_ratio=2.0,
        num_heads=2, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6], theta=10000, patch_size=2,
        qkv_bias=True, guidance_embed=True)
    image_model("flux", dm, (16, 8, 8), (6, 12),
                extra={"y": lambda b: torch.zeros(b, 8), "guidance": lambda b: torch.full((b,), 3.5)})
    dm = lambda: chroma.IntegratedChromaTransformer2DModel(  # noqa: E731
        in_channels=64, out_channels=64, context_in_dim=12, hidden_size=32, mlp_ratio=2.0, num_heads=2, depth=2,
        depth_single_blocks=2, axes_dim=[4, 6, 6], theta=10000, patch_size=2, qkv_bias=True, in_dim=64,
        out_dim=32, hidden_dim=16, n_layers=1, txt_ids_dims=[], vec_in_dim=8)
    image_model("chroma", dm, (16, 8, 8), (6, 12))
    dm = lambda: qwen.QwenImageTransformer2DModel(  # noqa: E731
        patch_size=2, in_channels=64, out_channels=16, num_layers=2,
                                          attention_head_dim=16, num_attention_heads=2, joint_attention_dim=12,
                                          axes_dims_rope=(4, 6, 6))
    image_model("qwen", dm, (16, 1, 8, 8), (6, 12))
    dm = lambda: wan.WanModel(  # noqa: E731
        model_type="t2v", patch_size=(1, 2, 2), text_len=6, in_dim=16, dim=32, ffn_dim=64,
                      freq_dim=16, text_dim=12, out_dim=16, num_heads=2, num_layers=2)
    image_model("wan", dm, (16, 2, 8, 8), (6, 12), t_scale=1000.0)
    for fam, z in (("lumina", False), ("zimage", True)):
        dim, heads = (256, 16) if z else (32, 2)
        dm = lambda z=z, dim=dim, heads=heads: lumina.NextDiT(  # noqa: E731
            patch_size=2, in_channels=16, dim=dim, n_layers=2, n_refiner_layers=1, n_heads=heads,
            n_kv_heads=heads, multiple_of=16, cap_feat_dim=12, axes_dims=(4, 6, 6), axes_lens=(8, 64, 64),
            z_image_modulation=z)
        image_model(fam, dm, (16, 8, 8), (6, 12), extra={"num_tokens": 6})
    dm = lambda: krea.SingleStreamDiT(  # noqa: E731
        features=32, tdim=16, txtdim=12, heads=2, kvheads=2, multiplier=2, layers=2, patch=2,
                              channels=16, txtlayers=2, txtheads=2, txtkvheads=2)
    image_model("krea", dm, (16, 1, 8, 8), (6, 2, 12))
    if ernie is not None:
        dm = lambda: ernie.ErnieImageModel(  # noqa: E731
            hidden_size=32, num_attention_heads=2, num_layers=2, ffn_hidden_size=64,
            in_channels=16, out_channels=16, patch_size=1, text_in_dim=12, rope_axes_dim=(4, 6, 6))
        image_model("ernie", dm, (16, 8, 8), (6, 12))
    dm = lambda: anima.Anima(  # noqa: E731
        in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, model_channels=32,
                     crossattn_emb_channels=12, adaln_lora_dim=8, num_blocks=2, num_heads=2)
    image_model("anima", dm, (16, 1, 8, 8), (6, 12))
    return out


for fam, dm, make in dit_models():
    from lib_speedcache import dit
    BUILT[fam] = dm
    got = dit.family_of(dm)
    ok(f"{install.host()} {fam}: detected as {got}", got == fam)
    key = dit.coefficients_for(dm, fam)[0]
    want = {"flux": "flux", "lumina": "lumina"}.get(fam)
    ok(f"{install.host()} {fam}: TeaCache rescaling {key}", key == want)
    if fam == "flux":
        a = dit.Adapter.__new__(dit.Adapter)
        a.coeff_key = "flux"
        a.originals = {dm.double_blocks[0]: (None, ["img", "txt", "vec"])}
        img, vec = torch.randn(1, 4, 32), torch.randn(1, 32)
        sig = a._signal(dm.double_blocks[0], "flux_double", (), {"img": img, "vec": vec}, img)
        ok(f"{install.host()} flux: TeaCache signal is the modulated input", sig.shape == img.shape
           and not torch.equal(sig, img))
    try:
        check(f"{install.host()} {fam}", dm, fam, make, [TEACACHE, FBCACHE])
    except Exception as e:
        import traceback
        traceback.print_exc()
        ok(f"{install.host()} {fam}: ran ({type(e).__name__}: {e})", False)


# ------------------------------------------------------------------ start / stop with a job

def fake_p(dm, total=10):
    from types import SimpleNamespace as NS
    den = NS(step=0, total_steps=total)
    return NS(sd_model=NS(forge_objects=NS(unet=NS(model=NS(diffusion_model=dm)))),
              sampler=NS(model_wrap_cfg=den)), den


if "sd1" in BUILT:
    dm = BUILT["sd1"]
    p, den = fake_p(dm)
    note = install.start(p, dict(method=FBCACHE, threshold=10.0, interval=3, depth=1, start=0.5, end=0.8,
                                 max_skips=0))
    x = torch.randn(2, 4, 16, 16)
    hits = []
    with torch.no_grad():
        for step in range(10):
            den.step = step
            before = install._active.hits
            dm(x, torch.tensor([500.0, 500.0]), context=torch.randn(1, 8, 16).repeat(2, 1, 1),
               transformer_options={"cond_or_uncond": [0, 1]})
            hits.append(install._active.hits - before)
    summary = install.stop()
    ok(f"start/end window follows the WebUI's step counter (hits by step {hits})",
       note is None and hits == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0] and install._active is None and "4 of 10" in summary)
    print("      " + summary)

if "flux" in BUILT:
    p, _ = fake_p(BUILT["flux"])
    note = install.start(p, dict(method=DEEPCACHE, threshold=0.1, interval=3, depth=1, start=0, end=1, max_skips=0))
    ok(f"DeepCache refuses Flux: {note}", note and "DeepCache" in note and install._active is None)
    real_host = install.host
    install.host = lambda: "forge"
    note = install.start(p, dict(method=FBCACHE, threshold=0.1, interval=3, depth=1, start=0, end=1, max_skips=0))
    install.host = real_host
    ok(f"Forge offers SD only: {note}", note and "not supported on this WebUI" in note and install._active is None)

print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED")
