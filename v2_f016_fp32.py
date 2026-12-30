#!/usr/bin/env python3
"""F016: retrain the F004 SmolVLA configuration with the trainable action expert in float32. Training environment's
Python (LeRobot 0.6.2, torch 2.11) for train / verify / eval; summary is standard library plus numpy-free JSON.

  python v2_f016_fp32.py train <lerobot-train arguments>        lerobot-train with trainable bf16 parameters cast to float32
                                                                 before the optimizer is built; logs the cast and sampled
                                                                 realised-versus-intended AdamW updates during training
  python v2_f016_fp32.py verify <out.json>                      preflight on a copy of the frozen F004 weights: dtypes, one
                                                                 AdamW step at six learning rates, forward/backward parity
  python v2_f016_fp32.py eval <checkpoint> <out.json> [bf16]    F006/F005 open-loop evaluation; float32 expert kept as trained
                                                                 (default) or rounded to bf16 by the stock loader ("bf16")
  python v2_f016_fp32.py updates <out.json>                     how far each checkpoint moved from the pretrained weights
  python v2_f016_fp32.py summary <out.json>                     comparison with F004 and the predeclared F016 decision

Nothing here changes the dataset, normalization, observation schema, action targets, architecture, frozen/trainable split,
schedule or loss: the only change is the storage dtype of the trainable parameters (and therefore of their AdamW state)."""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "traces/v2/train/f016_fp32"
F004_EVAL = ROOT / "docs/v2_f006/open_loop_108.json"                 # frozen F004 open-loop evaluation (F006 routine)
EVAL = {"fp32": ROOT / "docs/v2_f016/open_loop_fp32.json", "bf16": ROOT / "docs/v2_f016/open_loop_bf16_rounded.json"}
HELD_OUT_REF, IN_SAMPLE_REF = 0.352, 0.181                            # F004 approach errors (rounded, as stated in the brief)
MATERIAL_MAX, FIT_MAX, BAND = 0.317, 0.150, 0.10                      # predeclared in the F016 brief
PROBE_EVERY = 250


def group_of(name):
    return "action_expert" if "lm_expert" in name else "vlm" if ".vlm." in name or name.startswith("vlm.") else "projections"


def cast_trainable_to_fp32(policy):
    """Cast every trainable bf16 parameter to float32 in place (same Parameter objects, so module structure, hooks and
    requires_grad are untouched). Returns a report; refuses to cast anything outside the action expert."""
    import torch
    before, cast = collections.Counter(), []
    for n, p in policy.named_parameters():
        before[f"{'trainable' if p.requires_grad else 'frozen'}:{group_of(n)}:{str(p.dtype).replace('torch.', '')}"] += p.numel()
        if p.requires_grad and p.dtype == torch.bfloat16:
            if group_of(n) != "action_expert":
                raise RuntimeError(f"trainable bf16 parameter outside the action expert: {n}")
            p.data = p.data.float()
            cast.append(n)
    after = collections.Counter()
    for n, p in policy.named_parameters():
        after[f"{'trainable' if p.requires_grad else 'frozen'}:{group_of(n)}:{str(p.dtype).replace('torch.', '')}"] += p.numel()
    return {"cast_tensors": len(cast), "cast_elements": int(sum(dict(policy.named_parameters())[n].numel() for n in cast)),
            "parameters_before": dict(before), "parameters_after": dict(after)}


def adamw_intended(p, w_prev, st, group):
    """The update torch.optim.AdamW (decoupled weight decay, no amsgrad) intends for this step, computed in float32 from
    the optimizer's own post-step moments."""
    import math
    import torch
    lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
    t = float(st["step"])
    m, v = st["exp_avg"].float(), st["exp_avg_sq"].float()
    denom = v.sqrt() / math.sqrt(1 - b2 ** t) + eps
    return -lr * wd * w_prev - (lr / (1 - b1 ** t)) * m / denom, torch


def install_update_probe(opt, policy, path, every=PROBE_EVERY):
    """Every `every` optimizer steps, snapshot the trainable parameters before the step and compare the realised change
    with the update AdamW intended. Read-only with respect to training."""
    names = {id(p): n for n, p in policy.named_parameters()}
    s = {"calls": 0, "snap": None}

    def pre(o, args, kwargs):
        if s["calls"] % every == 0:
            s["snap"] = {id(p): p.detach().clone() for g in o.param_groups for p in g["params"] if p.requires_grad and p.grad is not None}

    def post(o, args, kwargs):
        if s["snap"] is not None:
            agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
            lr = None
            for g in o.param_groups:
                lr = g["lr"]
                for p in g["params"]:
                    if id(p) not in s["snap"]:
                        continue
                    w0 = s["snap"][id(p)].float()
                    intended, _ = adamw_intended(p, w0, o.state[p], g)
                    realised = p.detach().float() - w0
                    a = agg[f"{group_of(names[id(p)])}:{str(p.dtype).replace('torch.', '')}:state_{str(o.state[p]['exp_avg'].dtype).replace('torch.', '')}"]
                    mask = intended != 0
                    a[0] += int(mask.sum())
                    a[1] += int(((realised == 0) & mask).sum())
                    a[2] += p.numel()
                    a[3] += float(realised.abs().sum())
                    a[4] += float(intended.abs().sum())
            rec = {"optimizer_step": s["calls"] + 1, "lr": lr, "groups": {k: {"elements": v[2], "fraction_unchanged": v[1] / max(v[0], 1), "realised_over_intended": v[3] / max(v[4], 1e-30)} for k, v in agg.items()}}
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            s["snap"] = None
        s["calls"] += 1

    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)


def train(argv):
    import lerobot.scripts.lerobot_train as LT
    original = LT.make_optimizer_and_scheduler

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = cast_trainable_to_fp32(policy)
        opt, sched = original(cfg, policy)
        report["optimizer"] = {"class": type(opt).__name__, "defaults": {k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.defaults.items() if isinstance(v, (int, float, bool, tuple, type(None)))}}
        (out / "f016_cast.json").write_text(json.dumps(report, indent=1))
        install_update_probe(opt, policy, out / "f016_update_probe.jsonl")
        print("F016 cast:", json.dumps({k: report[k] for k in ("cast_tensors", "cast_elements", "parameters_after")}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train"] + argv
    LT.main()


# ---------------------------------------------------------------------------------------------------------------------- verify
def verify(out):
    """Preflight on a copy of the frozen F004 weights (the same architecture and trainable set as training): cast, then
    (a) dtypes of parameters and AdamW state, (b) one AdamW step at six learning rates from unchanged weights,
    (c) forward/backward parity of bf16 and float32 experts on identical batches, noise and flow time."""
    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import v2_f005_diagnose as F5
    import v2_f008_oracle as F8
    ckpt, dev = F5.CKPT, "cuda"
    pol16 = SmolVLAPolicy.from_pretrained(str(ckpt)).to(dev)
    pol32 = SmolVLAPolicy.from_pretrained(str(ckpt)).to(dev)
    pre, _ = make_pre_post_processors(pol16.config, pretrained_path=str(ckpt))
    report = cast_trainable_to_fp32(pol32)
    ds = LeRobotDataset("v2/f004_extract108", root=F8.SRC, delta_timestamps={"action": [i / 20 for i in range(pol16.config.chunk_size)]})
    loader = DataLoader(ds, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=2)
    batches = []
    for i, b in enumerate(loader):
        batches.append(pre(dict(b)))
        if i == 1:
            break
    res = {"feature": "V2-F016", "checkpoint_used_for_preflight": str(ckpt.relative_to(ROOT)), "cast": report}

    # (c) parity: same batch, noise and time; eval mode (dropout off) for the loss comparison
    H, A = pol16.config.chunk_size, pol16.config.max_action_dim
    parity = []
    for bi, b in enumerate(batches):
        g = torch.Generator(device=dev).manual_seed(bi)
        noise = torch.randn((16, H, A), generator=g, device=dev)
        tm = torch.rand(16, generator=g, device=dev) * 0.999 + 0.001
        row = {}
        for tag, pol in (("bf16", pol16), ("fp32", pol32)):
            pol.train()
            pol.zero_grad(set_to_none=True)
            loss, _ = pol.forward(dict(b), noise=noise.clone(), time=tm.clone())
            loss.backward()
            tr = [(n, p) for n, p in pol.named_parameters() if p.requires_grad]
            row[tag] = {"loss": float(loss.detach()), "trainable_tensors": len(tr), "tensors_without_gradient": sum(p.grad is None for _, p in tr),
                        "tensors_with_all_zero_gradient": sum(p.grad is not None and not bool(p.grad.any()) for _, p in tr),
                        "nonfinite_gradient_tensors": sum(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for _, p in tr),
                        "gradient_norm": float(torch.sqrt(sum((p.grad.float() ** 2).sum() for _, p in tr if p.grad is not None))),
                        "gradient_dtypes": dict(collections.Counter(str(p.grad.dtype) for _, p in tr if p.grad is not None))}
            pol.zero_grad(set_to_none=True)
        # inference parity and image conditioning: same seed, original versus blanked images
        pred = {}
        for tag, pol in (("bf16", pol16), ("fp32", pol32)):
            pol.eval()
            for img in ("original", "blank"):
                bb = dict(b)
                if img == "blank":
                    for k in bb:
                        if k.startswith("observation.images."):
                            bb[k] = torch.zeros_like(bb[k])
                pol.reset()
                torch.manual_seed(7)
                torch.cuda.manual_seed_all(7)
                with torch.inference_mode():
                    pred[(tag, img)] = pol.predict_action_chunk(bb).float()
        d = lambda x, y: float((pred[x] - pred[y]).abs().mean())
        row["prediction_mean_abs_difference_normalized"] = {"bf16_vs_fp32_original_images": d(("bf16", "original"), ("fp32", "original")),
                                                            "bf16_original_vs_blank": d(("bf16", "original"), ("bf16", "blank")),
                                                            "fp32_original_vs_blank": d(("fp32", "original"), ("fp32", "blank"))}
        parity.append(row)
        print(json.dumps(row), flush=True)
    res["forward_backward_parity"] = parity

    # (b) one AdamW step at representative learning rates, from the unchanged (cast) weights, gradients from batch 0
    pol32.train()
    params = [(n, p) for n, p in pol32.named_parameters() if p.requires_grad]
    init = {n: p.detach().clone() for n, p in params}
    steps = []
    for lr in (1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2.5e-6):
        with torch.no_grad():
            for n, p in params:
                p.copy_(init[n])
        opt = pol32.config.get_optimizer_preset().build([p for _, p in params])
        for gr in opt.param_groups:
            gr["lr"] = lr
        pol32.zero_grad(set_to_none=True)
        loss, _ = pol32.forward(dict(batches[0]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in params], pol32.config.optimizer_grad_clip_norm)
        opt.step()
        agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
        for n, p in params:
            w0 = init[n].float()
            intended, _ = adamw_intended(p, w0, opt.state[p], opt.param_groups[0])
            realised = p.detach().float() - w0
            a = agg[f"{group_of(n)}:{str(p.dtype).replace('torch.', '')}"]
            mask = intended != 0
            a[0] += int(mask.sum())
            a[1] += int(((realised == 0) & mask).sum())
            a[2] += p.numel()
            a[3] += float(realised.abs().sum())
            a[4] += float(intended.abs().sum())
        steps.append({"lr": lr, "optimizer_state_dtypes": dict(collections.Counter(str(s["exp_avg"].dtype) for s in opt.state.values())),
                      "groups": {k: {"parameters": v[2], "fraction_unchanged_after_the_step": v[1] / max(v[0], 1), "realised_over_intended_update_magnitude": v[3] / max(v[4], 1e-30)} for k, v in agg.items()}})
        print(json.dumps(steps[-1]), flush=True)
        del opt
    res["single_step_updates_fp32"] = steps
    res["single_step_updates_bf16_f015"] = "docs/v2_f015/precision.json (same procedure on the uncast F004 weights)"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- eval
def load_fp32(ckpt, device="cuda"):
    """SmolVLAPolicy.from_pretrained builds the expert in bf16 and copies the stored tensors into it, which would round a
    float32-trained expert. Build the same model, cast the trainable bf16 parameters to float32, then load the weights."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors import safe_open
    from safetensors.torch import load_model
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    policy = SmolVLAPolicy(cfg)
    cast_trainable_to_fp32(policy)
    missing, unexpected = load_model(policy, str(Path(ckpt) / "model.safetensors"), strict=False)
    assert not unexpected, unexpected
    policy.to(device).eval()
    sd = dict(policy.named_parameters())
    with safe_open(str(Path(ckpt) / "model.safetensors"), "pt") as f:        # loaded values must equal the stored ones bit for bit
        for k in f.keys():
            if k in sd:
                t = f.get_tensor(k)
                assert sd[k].dtype == t.dtype and bool((sd[k].detach().cpu() == t).all()), k
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    return policy, pre, post


def evaluate(ckpt, out, mode="fp32"):
    import v2_f006_scaling as F6
    import v2_smolvla_eval as SE
    if mode == "fp32":
        SE.load = load_fp32                     # F6.evaluate imports `load` from v2_smolvla_eval at call time
    F6.evaluate(108, ckpt, out)
    r = json.loads(Path(out).read_text())
    r.update({"feature": "V2-F016", "routine": "v2_f006_scaling.evaluate (frozen F006/F005 open-loop protocol, noise seed = chunk start)",
              "weights": "float32 expert as trained" if mode == "fp32" else "stock SmolVLAPolicy.from_pretrained: expert stored in float32, rounded to bf16 on load"})
    Path(out).write_text(json.dumps(r, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- updates
def updates(out):
    """Fraction of trainable-parameter elements identical to the pretrained base, and mean relative change, per checkpoint."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    import v2_f005_diagnose as F5
    base_file = hf_hub_download("lerobot/smolvla_base", "model.safetensors", local_files_only=True)
    with safe_open(base_file, "pt") as f:
        base = {k: f.get_tensor(k) for k in f.keys() if "lm_expert" in k or ".vlm." not in k}
    runs = {"F004 (bf16 expert) 20000": F5.CKPT}
    for c in sorted((OUT_DIR / "checkpoints").glob("[0-9]*")):
        runs[f"F016 (fp32 expert) {int(c.name)}"] = c / "pretrained_model"
    res = {"feature": "V2-F016", "reference": "lerobot/smolvla_base model.safetensors (the shared initialization)", "runs": {}}
    for name, c in runs.items():
        agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
        with safe_open(str(c / "model.safetensors"), "pt") as f:
            for k in f.keys():
                if k not in base or ".vlm." in k:
                    continue
                a, b0 = f.get_tensor(k).float(), base[k].float()
                if a.shape != b0.shape:
                    continue
                v = agg[f"{group_of(k)}:{str(f.get_slice(k).get_dtype()).lower()}"]
                v[0] += a.numel()
                v[1] += int((a == b0).sum())
                v[2] += float((a - b0).abs().sum())
                v[3] += float(b0.abs().sum())
        res["runs"][name] = {k: {"elements": v[0], "fraction_identical_to_base": v[1] / v[0], "mean_relative_change": v[2] / max(v[3], 1e-30)} for k, v in agg.items()}
        print(name, json.dumps(res["runs"][name]), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- summary
def classify(in_sample, held_out):
    """Predeclared F016 rule (approach error, arm error over training action std, executed positions 0-9)."""
    within = lambda x, ref: abs(x - ref) / ref <= BAND
    if held_out <= MATERIAL_MAX:
        label = "material generalization improvement"
    elif in_sample <= FIT_MAX and within(held_out, HELD_OUT_REF):
        label = "fitting-only improvement"
    elif within(held_out, HELD_OUT_REF) and within(in_sample, IN_SAMPLE_REF):
        label = "no meaningful effect"
    else:
        label = "mixed (no predeclared class applies)"
    return {"held_out_approach_error": held_out, "in_sample_approach_error": in_sample, "generalization_gap": held_out - in_sample,
            "held_out_change_from_f004": (held_out - HELD_OUT_REF) / HELD_OUT_REF, "in_sample_change_from_f004": (in_sample - IN_SAMPLE_REF) / IN_SAMPLE_REF, "classification": label,
            "thresholds": {"material_held_out_max": MATERIAL_MAX, "fit_in_sample_max": FIT_MAX, "band": BAND, "held_out_reference": HELD_OUT_REF, "in_sample_reference": IN_SAMPLE_REF}}


def summary(out):
    from v2_f007_control import row
    runs = {"F004 (bf16 expert)": F004_EVAL, "F016 (fp32 expert, as trained)": EVAL["fp32"], "F016 (fp32-trained, rounded to bf16 on load)": EVAL["bf16"]}
    tab = {}
    for name, p in runs.items():
        if not p.exists():
            continue
        R = json.loads(p.read_text())["sets"]
        tab[name] = {s: row(R[s]) for s in ("held_out_val", "in_sample_27")}
        ap = {"held_out": R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], "in_sample": R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        tab[name]["approach"] = ap | {"gap": ap["held_out"] - ap["in_sample"]}
    primary = "F016 (fp32 expert, as trained)"
    res = {"feature": "V2-F016", "decision": classify(tab[primary]["approach"]["in_sample"], tab[primary]["approach"]["held_out"]), "decided_on": primary, "runs": tab}
    if "F016 (fp32-trained, rounded to bf16 on load)" in tab:
        b = tab["F016 (fp32-trained, rounded to bf16 on load)"]["approach"]
        res["decision_if_rounded_to_bf16_on_load"] = classify(b["in_sample"], b["held_out"])["classification"]
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"decision": res["decision"], "approach": {k: v["approach"] for k, v in tab.items()}}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "train":
        train(a[2:])
    elif len(a) > 2 and a[1] == "verify":
        verify(a[2])
    elif len(a) > 3 and a[1] == "eval":
        evaluate(a[2], a[3], a[4] if len(a) > 4 else "fp32")
    elif len(a) > 2 and a[1] == "updates":
        updates(a[2])
    elif len(a) > 2 and a[1] == "summary":
        summary(a[2])
    else:
        sys.exit(__doc__)
