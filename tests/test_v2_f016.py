"""F016: float32 action-expert retraining (v2_f016_fp32.py). CPU only; no SmolVLA weights needed."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import v2_f016_fp32 as F  # noqa: E402

torch = pytest.importorskip("torch")


class Toy(torch.nn.Module):
    """Mimics the SmolVLA split: frozen bf16 VLM, trainable bf16 expert, trainable fp32 projection."""

    def __init__(self):
        super().__init__()
        self.vlm = torch.nn.Linear(4, 4).to(torch.bfloat16)
        self.lm_expert = torch.nn.Linear(4, 4).to(torch.bfloat16)
        self.action_in_proj = torch.nn.Linear(4, 4)
        for p in self.vlm.parameters():
            p.requires_grad = False


def test_predeclared_thresholds():
    assert (F.HELD_OUT_REF, F.IN_SAMPLE_REF, F.MATERIAL_MAX, F.FIT_MAX, F.BAND) == (0.352, 0.181, 0.317, 0.150, 0.10)


def test_references_match_the_frozen_f004_evaluation():
    R = json.loads(F.F004_EVAL.read_text())["sets"]
    assert round(R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], 3) == F.HELD_OUT_REF
    assert round(R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], 3) == F.IN_SAMPLE_REF


def test_classification_rule():
    c = lambda i, h: F.classify(i, h)["classification"]
    assert c(0.10, 0.317) == "material generalization improvement" and c(0.20, 0.30) == "material generalization improvement"
    assert c(0.150, 0.352) == "fitting-only improvement" and c(0.12, 0.387) == "fitting-only improvement"
    assert c(0.181, 0.352) == "no meaningful effect" and c(0.17, 0.33) == "no meaningful effect"
    assert c(0.12, 0.39).startswith("mixed") and c(0.16, 0.33).startswith("mixed") and c(0.25, 0.35).startswith("mixed")


def test_cast_changes_only_trainable_bf16_expert_parameters():
    m = Toy()
    ids = {n: id(p) for n, p in m.named_parameters()}
    r = F.cast_trainable_to_fp32(m)
    assert r["cast_tensors"] == 2 and r["cast_elements"] == 20
    assert all(p.dtype == torch.float32 for p in m.lm_expert.parameters())
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in m.vlm.parameters())
    assert {n: id(p) for n, p in m.named_parameters()} == ids                 # same Parameter objects
    m.vlm.weight.requires_grad = True                                          # a trainable bf16 tensor outside the expert is refused
    with pytest.raises(RuntimeError):
        F.cast_trainable_to_fp32(m)


def test_intended_update_matches_torch_adamw_and_probe_records_it(tmp_path):
    m = Toy()
    F.cast_trainable_to_fp32(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
    F.install_update_probe(opt, m, tmp_path / "probe.jsonl", every=2)
    x = torch.randn(3, 4)
    for _ in range(3):
        w0 = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        opt.zero_grad()
        (m.lm_expert(x) + m.action_in_proj(x)).pow(2).sum().backward()
        opt.step()
        for n, p in m.named_parameters():
            if p.requires_grad:
                intended, _ = F.adamw_intended(p, w0[n], opt.state[p], opt.param_groups[0])
                assert torch.allclose(p.detach() - w0[n], intended, atol=1e-7)
    rec = [json.loads(line) for line in (tmp_path / "probe.jsonl").read_text().splitlines()]
    assert [r["optimizer_step"] for r in rec] == [1, 3]
    g = rec[0]["groups"]["action_expert:float32:state_float32"]
    assert g["elements"] == 20 and g["fraction_unchanged"] == 0 and abs(g["realised_over_intended"] - 1) < 1e-5


def test_bf16_storage_loses_small_updates_the_probe_detects(tmp_path):
    """The F015 defect reproduced in miniature: a bf16 parameter with a step far below its resolution does not move."""
    m = Toy()
    m.lm_expert.weight.data.fill_(1.0)
    opt = torch.optim.AdamW([m.lm_expert.weight], lr=1e-5, weight_decay=0.0)
    F.install_update_probe(opt, m, tmp_path / "probe.jsonl", every=1)
    opt.zero_grad()
    m.lm_expert(torch.randn(3, 4).to(torch.bfloat16)).float().pow(2).sum().backward()
    opt.step()
    g = json.loads((tmp_path / "probe.jsonl").read_text().splitlines()[0])["groups"]["action_expert:bfloat16:state_bfloat16"]
    assert g["fraction_unchanged"] == 1.0 and g["realised_over_intended"] == 0.0
