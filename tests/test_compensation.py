"""The three-condition compensation experiment and the across-the-midline prediction."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def experiment():
    return _load("compensation_experiment")


@pytest.fixture(scope="module")
def prediction():
    return _load("compensation_prediction")


def test_enhanced_stimulates_the_healthy_twin_not_the_damaged_area(experiment):
    """Condition C must stimulate the OTHER side's matching area, never the damaged one."""
    for area, expected in (("L_V1", "R_V1"), ("R_4", "L_4")):
        targets = experiment.enhanced(area)["stimulation"]["targets"]
        assert [t["area"] for t in targets] == [expected]
        assert targets[0]["area"] != area


def test_enhanced_pushes_compensation_but_never_repairs(experiment):
    """Enhanced compensation may take over more and strengthen links; it must not heal tissue."""
    cfg = experiment.enhanced("L_V1")
    assert cfg["corpus_callosum"]["takeover_gain"] > 3.0      # above the calibrated natural value
    assert cfg["corpus_callosum"]["plasticity_gain"] > 1.5
    assert "recovery" not in cfg                              # repair stays off (retain.yaml)


def test_the_gradient_test_reports_a_shuffled_control(experiment):
    """A correlation with no control beside it is not a result."""
    twin = {f"L_{i}": 0.2 + 0.004 * i for i in range(100)}
    rows = [{"area": a, "support": 0.5 * r} for a, r in twin.items()]      # perfectly related
    g = experiment.gradient_test(rows, twin)
    assert g["correlation"] > 0.95
    assert "shuffled_mean" in g and "shuffled_95" in g
    assert g["beats_shuffled"] is True


def test_the_gradient_test_fails_when_support_is_flat(experiment):
    """If the model helps everywhere equally, the biological story must NOT be supported."""
    twin = {f"L_{i}": 0.2 + 0.004 * i for i in range(100)}
    rng = np.random.default_rng(0)
    rows = [{"area": a, "support": float(rng.normal(0.3, 0.01))} for a in twin]
    g = experiment.gradient_test(rows, twin)
    assert g["beats_shuffled"] is False


def test_model_a_carries_no_information_across_the_midline(prediction):
    """The whole comparison is void if Model A can see across the midline."""
    across = ("twin", "cross")
    for key in prediction.A_KEYS:
        assert not any(word in key for word in across), key
    assert "@twin" not in prediction.A_KEYS
    assert "@twin" in prediction.B_EXTRA and "@twin" in prediction.T_KEYS


def test_the_profiles_are_kept_at_equal_detail(prediction):
    """Both models must compare per-area profiles, not a summary against a profile."""
    assert "@within" in prediction.A_KEYS
    rng = np.random.default_rng(1)
    ts = rng.normal(size=(120, 360))
    f = prediction.features(ts)
    assert f is not None
    assert np.asarray(f["_twin_profile"]).shape == (180,)
    assert np.asarray(f["_within_profile"]).shape == (360,)


def test_a_scan_with_too_few_measured_areas_is_refused(prediction):
    ts = np.zeros((120, 360))
    ts[:, :50] = np.random.default_rng(2).normal(size=(120, 50))
    assert prediction.features(ts) is None


def test_splits_never_put_one_person_in_both_halves(prediction):
    rows = [{"id": f"p{i // 2}", "group": "MCI" if i % 2 else "CN"} for i in range(40)]
    for tr, te, _ in prediction.splits(rows, n=5):
        assert not ({r["id"] for r in tr} & {r["id"] for r in te})
        assert len(tr) + len(te) == len(rows)
