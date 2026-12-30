"""F012 spatial readout (v2_f012_spatial.py): head shapes, attention normalization, token layout. Needs numpy and torch."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
import v2_f012_spatial as F  # noqa: E402


def test_attention_head_shapes_and_weights():
    torch.manual_seed(0)
    net = F.make_head(torch)
    tok, st = torch.randn(5, F.N_TOK, F.D_TOK), torch.randn(5, 26)
    net.eval()
    y, w = net(tok, st, return_attention=True)
    assert y.shape == (5, 6) and w.shape == (5, F.N_TOK)
    assert torch.allclose(w.sum(1), torch.ones(5), atol=1e-5) and (w >= 0).all()
    assert sum(p.numel() for p in net.parameters()) < 400_000                                  # small head
    perm = torch.randperm(F.N_TOK)
    y2 = net(tok[:, perm], st)                                                                  # camera and position embeddings make token order matter
    assert not torch.allclose(y, y2)


def test_attention_depends_on_state_and_tokens():
    torch.manual_seed(1)
    net = F.make_head(torch).eval()
    tok, st = torch.randn(2, F.N_TOK, F.D_TOK), torch.randn(2, 26)
    _, w1 = net(tok, st, return_attention=True)
    _, w2 = net(tok, st + 1.0, return_attention=True)
    assert not torch.allclose(w1, w2)                                                           # the query is state-conditioned


def test_decision_rule_and_references():
    assert F.decide(0.24, 0.369)["classification"] == "vision-supported subgoal learning"
    assert F.decide(0.33, 0.369)["classification"] == "intermediate or mixed"                  # 10.6% better but above 0.317
    assert F.decide(0.36, 0.369)["classification"] == "poor frozen-feature representation"
    assert F.REF == {"oracle": 0.227, "state_only_cascade_f011": 0.369, "mean_pooled_vision_cascade_f011": 0.401, "smolvla_f004": 0.352, "hold_previous": 0.184}


def test_recorded_tokens_match_f011_features():
    p = F.TOK_DIR / "tokens_meta.json"
    if not p.exists():
        pytest.skip("tokens not cached")
    m = json.loads(p.read_text())
    assert m["tokens"] == 192 and m["dim"] == 960 and m["every"] == 8 and m["episodes"] == 119
    assert m["f011_consistency_max_abs_difference_of_camera_means"] < 0.2                       # same tensor as F011 up to reduced-precision batch effects
