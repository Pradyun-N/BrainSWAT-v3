"""Retained-function mode, the twin link and the left-right correlation helpers."""
import sys
from pathlib import Path

import numpy as np
import pytest

from brain_model import anatomy
from brain_model.homotopic import N, area_means, fisher_fc, split_sides, twin

HAS_HCP = Path("data/processed/hcp_brain.npz").exists()
needs_hcp = pytest.mark.skipif(not HAS_HCP, reason="real brain file not prepared")


def test_split_sides_uses_x_and_drops_the_midline():
    lab = np.full((11, 1, 1), 7)
    aff = np.eye(4)
    aff[0, 3] = -5                                           # x runs from -5 to 5 mm
    out = split_sides(lab, aff, gap=3).ravel()
    assert out.tolist() == [7, 7, 7, 0, 0, 0, 0, 0, 187, 187, 187]


def test_twin_correlation_finds_a_shared_signal():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 6, 6, 400))
    data[:, :, :3] += 3 * rng.normal(size=400)               # area 1 shares a signal across sides; area 2 does not
    lab = np.zeros((2, 6, 6), int)
    lab[0, :, :3], lab[1, :, :3], lab[0, :, 3:], lab[1, :, 3:] = 1, 1 + N, 2, 2 + N
    ts, count = area_means(data, lab)
    t = twin(fisher_fc(ts))
    assert count[0] == 18 and np.isnan(ts[0, 5])
    assert np.tanh(t[0]) > 0.9 and abs(np.tanh(t[1])) < 0.2


@needs_hcp
def test_mirror_weight_one_is_the_old_behaviour_and_zero_is_fibres_only():
    a = {"source": "hcp", "file": "data/processed/hcp_brain.npz"}
    both, one = anatomy.callosal_wiring(a, "both", N)[0], anatomy.callosal_wiring(a, "both", N, 1.0)[0]
    assert np.array_equal(both, one)
    assert np.allclose(anatomy.callosal_wiring(a, "both", N, 0.0)[0], anatomy.callosal_wiring(a, "real", N)[0])


@needs_hcp
def test_damage_never_shrinks_when_repair_is_off():
    from brain_model.patient import patient_config, patient_from_area
    from brain_model.retention import _configs
    from brain_model.simulation.runner import run_simulation
    base, care = _configs("configs/hcp.yaml")
    run = run_simulation(patient_config(base, care, patient_from_area("L_44", 0.8, "stroke")), with_lesion=True)
    assert (np.diff(run["left_damage"], axis=0) >= -1e-9).all() and run["left_damage"][-1].max() > 0.5


def test_partial_correlation_finds_a_real_link_and_not_a_fake_one():
    sys.path.insert(0, str(Path("scripts").resolve()))
    from arc_retention import COV, partial
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(150):
        r = {c: float(rng.uniform(1, 5)) for c in COV}
        x = rng.normal()
        rows.append({**r, "x": x, "noise": rng.normal(), "aq": 5 * x - 4 * r["lesion_ml"] + rng.normal()})
    assert partial(rows, "x", n=500)["p"] < 0.01 and partial(rows, "x", n=500)["r"] > 0.8
    assert abs(partial(rows, "noise", n=500)["r"]) < 0.25
