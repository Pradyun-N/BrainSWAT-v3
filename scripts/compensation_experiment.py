"""The three-condition compensation experiment (owner's request, 2027-01-01).

For ONE damaged brain, run three conditions with the SAME damage, the same job, the same length and
the SAME random noise, changing only what the other hemisphere is allowed to do:

  A  no compensation        corpus callosum cut (strength 0) - the computational control
  B  natural compensation   the calibrated bridge: links into damaged areas strengthen and the
                            healthy side takes on more of the damaged side's job (care.yaml)
  C  enhanced compensation  the same mechanisms pushed harder, plus stimulation of the healthy
                            matching area. NO tissue repair in any condition (retain.yaml).

Outputs per case: retained function in each condition (1 = as before the damage).
  support          = B - A   what the other hemisphere contributes by itself
  enhanced_gain    = C - B   what pushing it harder adds on top

WHAT THIS IS AND IS NOT
  A and C are counterfactuals: no dataset observes the same patient with compensation switched off,
  or switched up. These are SIMULATION results from a calibrated model, never observed outcomes.
  B > A is partly true BY CONSTRUCTION, because the bridge adds input to a damaged area. So the
  honest, falsifiable test is not "is B > A" but:

    THE GRADIENT TEST: does the support the model produces track the left-right twin correlation
    MEASURED in 475 healthy people (R3-REF-9)? The model was never fitted to make this happen, so it
    can fail. If support is large where twins are tightly coupled (V1 0.91, motor 0.88) and small
    where they are not (insula 0.26, frontal 0.38-0.41), the mechanism follows real biology.
    If support is flat across that range, the model is just adding input everywhere and the
    biological story is not supported.

Usage: python scripts/compensation_experiment.py [--seeds 8] [--workers 3] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from brain_model import diseases  # noqa: E402
from brain_model.patient import deep_merge, patient_config, patient_from_area  # noqa: E402
from brain_model.planning import variant  # noqa: E402
from brain_model.reference import load_band  # noqa: E402
from brain_model.simulation.outcome import healthy_reference, run_patient  # noqa: E402
from brain_model.utils import load_config  # noqa: E402

BASE = "configs/hcp.yaml"
OUT = Path("results/compensation")

# Enhanced compensation: the same mechanisms, pushed. Chosen to stay physiologically plausible -
# the healthy side cannot do more than a few times its normal share, and nothing is repaired.
def enhanced(area: str) -> dict:
    """Enhanced compensation for one case: the same mechanisms pushed, plus stimulation of the
    HEALTHY matching area (the twin on the other side). Nothing is repaired."""
    mirror = ("R_" if area.startswith("L_") else "L_") + area[2:]
    return {
        "corpus_callosum": {"takeover_gain": 6.0, "plasticity_gain": 3.0, "plasticity_rate": 0.0178},
        "stimulation": {"targets": [{"area": mirror, "strength": 0.3}]},
    }


def _configs() -> tuple[dict, dict]:
    care = deep_merge(load_config("configs/care.yaml"), load_config("configs/retain.yaml"))
    care = deep_merge(care, {"therapy": {"mode": "none"}, "stimulation": {"targets": []}})
    return load_config(BASE), care


def twin_by_area() -> dict[str, float]:
    """Measured twin correlation per area, from the healthy reference band (475 controls)."""
    band = load_band("results/reference/healthy.npz")
    r = np.tanh(np.asarray(band["mean"], float))
    names = [str(x) for x in np.load("data/processed/hcp_brain.npz", allow_pickle=True)["names"][:180]]
    return {n: float(v) for n, v in zip(names, r) if np.isfinite(v)}


def disease_patient(disorder: str, severity: float) -> dict:
    """A patient from a disease profile rather than one clicked area. For Alzheimer's the damage
    starts in the entorhinal areas of BOTH sides (left 1.0, right 0.8 in the profile), which is the
    whole difficulty: the hemisphere meant to help is itself becoming ill.
    The '_healthy_helper' variant keeps the other side intact, to show how much of the lost support
    is caused by the helper being damaged too. That variant is a WHAT-IF, not a real disease."""
    name = disorder.replace("_healthy_helper", "")
    profile = diseases.get(name)
    if profile is None:
        raise ValueError(f"no disease profile named {name}")
    if disorder.endswith("_healthy_helper"):
        import copy as _copy
        profile = _copy.deepcopy(profile)
        profile["seed"]["sides"] = {"left": 1.0}
    return diseases.make_patient(profile, severity=severity)


def one(case: tuple) -> dict:
    """Run A, B and C for one (area, severity, disorder, seed) with identical noise."""
    area, severity, disorder, seed = case
    row = {"area": area, "severity": severity, "disorder": disorder, "seed": seed}
    try:
        base, care = _configs()
        patient = (disease_patient(disorder, severity) if area is None
                   else patient_from_area(area, severity, disorder))
        cfg = variant(patient_config(base, care, patient), seed=int(seed))

        b, _ = run_patient(cfg, healthy_reference(cfg))                      # B natural
        cut = variant(cfg, corpus_callosum={"strength": 0.0})
        a, _ = run_patient(cut, healthy_reference(cut))                      # A none
        target = area or max(patient["damage"], key=patient["damage"].get)
        up = variant(patient_config(base, deep_merge(care, enhanced(target)), patient), seed=int(seed))
        c, _ = run_patient(up, healthy_reference(up))                        # C enhanced

        for name, res in (("none", a), ("natural", b), ("enhanced", c)):
            for t in THRESHOLDS:
                row[f"weeks_above_{t}_{name}"] = weeks_above(res["weekly_function"], t)
        row.update(
            job=cfg["therapy"]["function"],
            retained_none=a["final_function"],
            retained_natural=b["final_function"],
            retained_enhanced=c["final_function"],
            support=b["final_function"] - a["final_function"],
            enhanced_gain=c["final_function"] - b["final_function"],
            lowest_natural=b["lowest_function"],
        )
    except Exception as e:  # noqa: BLE001 - record and keep going
        row["error"] = f"{type(e).__name__}: {e}"
    return row


THRESHOLDS = (0.8, 0.7, 0.6, 0.5)


def weeks_above(weekly: list[float], threshold: float) -> float:
    """How many WEEKS the job stayed at or above `threshold` before first falling below it.
    If it never falls below, the whole run is returned (a floor, not the true answer)."""
    w = np.asarray(weekly, float)
    below = np.flatnonzero(w < threshold)
    return float(below[0]) if len(below) else float(len(w))


def boot(x: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% interval from resampling cases."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def gradient_test(rows: list[dict], twin: dict[str, float], seed: int = 0) -> dict:
    """Does the support the model produces track the MEASURED twin correlation?
    Reported with a shuffled-area control, so a spurious correlation is visible."""
    pairs = [(twin[r["area"]], r["support"]) for r in rows
             if r.get("area") in twin and np.isfinite(r.get("support", np.nan))]
    if len(pairs) < 8:
        return {"n": len(pairs)}
    tr = np.array([p[0] for p in pairs])
    sup = np.array([p[1] for p in pairs])
    real = float(np.corrcoef(tr, sup)[0, 1])
    rng = np.random.default_rng(seed)
    shuffled = [float(np.corrcoef(rng.permutation(tr), sup)[0, 1]) for _ in range(500)]
    return {
        "n": len(pairs),
        "correlation": real,
        "shuffled_mean": float(np.mean(shuffled)),
        "shuffled_95": float(np.percentile(np.abs(shuffled), 95)),
        "beats_shuffled": bool(abs(real) > np.percentile(np.abs(shuffled), 95)),
    }


def report(rows: list[dict], twin: dict[str, float]) -> str:
    ok = [r for r in rows if "error" not in r]
    bad = [r for r in rows if "error" in r]
    L = ["# Does the other hemisphere keep function? Three conditions", ""]
    L += [f"{len(ok)} cases ran, {len(bad)} failed. Same damage, same job, same length and the same",
          "random noise in every condition: only what the other hemisphere may do changes.", ""]
    L += ["**A and C are counterfactuals.** No dataset observes the same patient with compensation",
          "switched off or pushed up, so these are simulation results from a calibrated model, not",
          "observed patient outcomes. Nothing is repaired in any condition.", ""]

    L += ["## Retained function (1 = as before the damage)", "",
          "| Condition | Mean retained | 95% interval |", "|---|---|---|"]
    for key, label in (("retained_none", "A  no compensation (callosum cut)"),
                       ("retained_natural", "B  natural compensation"),
                       ("retained_enhanced", "C  enhanced compensation")):
        m, lo, hi = boot([r[key] for r in ok])
        L.append(f"| {label} | {m:.3f} | {lo:.3f} to {hi:.3f} |")
    L.append("")

    m, lo, hi = boot([r["support"] for r in ok])
    L += [f"* **support (B - A) = {m:+.3f}**, 95% interval {lo:+.3f} to {hi:+.3f}"]
    m, lo, hi = boot([r["enhanced_gain"] for r in ok])
    L += [f"* **enhanced gain (C - B) = {m:+.3f}**, 95% interval {lo:+.3f} to {hi:+.3f}", ""]
    L += ["An interval that does not cross 0 means the difference is consistent across cases.",
          "B above A is partly true BY CONSTRUCTION: the bridge adds input to a damaged area.",
          "The test below is the one that can fail.", ""]

    L += ["## How much TIME does the help buy?", "",
          "Weeks the job stayed at or above a level before first dropping below it. The difference",
          "is the time the other hemisphere buys in the model. A run that never drops below a level",
          "counts as the whole run, so these are floors, not the true wait.", "",
          "| Level | A none | B natural | C enhanced | B - A (weeks bought) |", "|---|---|---|---|---|"]
    for t in THRESHOLDS:
        vals = {}
        for name in ("none", "natural", "enhanced"):
            key = f"weeks_above_{t}_{name}"
            vals[name] = float(np.mean([r[key] for r in ok if key in r])) if ok else float("nan")
        bought, lo, hi = boot([r[f"weeks_above_{t}_natural"] - r[f"weeks_above_{t}_none"]
                               for r in ok if f"weeks_above_{t}_none" in r])
        L.append(f"| {t:.1f} | {vals['none']:.1f} | {vals['natural']:.1f} | {vals['enhanced']:.1f} | "
                 f"**{bought:+.1f}** ({lo:+.1f} to {hi:+.1f}) |")
    L.append("")

    g = gradient_test(ok, twin)
    L += ["## THE GRADIENT TEST (this one can fail)", ""]
    if g.get("n", 0) < 8:
        L.append(f"Not enough cases ({g.get('n', 0)}).")
    else:
        L += [f"Support against the twin correlation measured in 475 healthy people, over {g['n']} cases:", "",
              f"* **correlation r = {g['correlation']:+.3f}**",
              f"* shuffled-area control: mean {g['shuffled_mean']:+.3f}, 95% of shuffles stay within "
              f"±{g['shuffled_95']:.3f}",
              f"* beats the shuffled control: **{'YES' if g['beats_shuffled'] else 'NO'}**", "",
              "A clear positive correlation means the help the model produces is largest exactly where",
              "the two hemispheres are genuinely most alike in real people - the model was never fitted",
              "to do this, so it is evidence that the mechanism follows the biology. A flat or negative",
              "result means the model is adding input everywhere and the biological story is NOT supported.", ""]

    by_area: dict[str, list[float]] = {}
    for r in ok:
        by_area.setdefault(r["area"], []).append(r["support"])
    if by_area:
        L += ["## Support per damaged area, against how alike the twins are", "",
              "| Damaged area | Twin r (measured) | Support (B - A) | Cases |", "|---|---|---|---|"]
        for a in sorted(by_area, key=lambda a: -twin.get(a, 0)):
            L.append(f"| {a} | {twin.get(a, float('nan')):.2f} | {np.mean(by_area[a]):+.3f} | {len(by_area[a])} |")
        L.append("")

    L += ["---", "",
          "These are model results. They do not show that stimulating a patient would keep this much",
          "function, and nothing here is a claim that the disease was slowed, healed or cured."]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=8, help="repeats per area and severity")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="stop after N cases (for a timing check)")
    p.add_argument("--severities", default="0.5,0.9")
    p.add_argument("--disorder", default="stroke",
                   help="stroke (damage one clicked area) or a disease profile such as alzheimers, "
                        "optionally with _healthy_helper to keep the other side intact")
    p.add_argument("--out", default="", help="write into results/compensation/<out> instead")
    p.add_argument("--all-areas", action="store_true",
                   help="every measured left area (180), not just the spanning set")
    args = p.parse_args()

    twin = twin_by_area()
    # Areas spanning the MEASURED twin range, so the gradient test has something to bite on:
    # tightly coupled primary areas, mid-range, and the weakly coupled association areas where
    # early Alzheimer's lands.
    areas = ["L_V1", "L_4", "L_V2", "L_3b", "L_7m", "L_MT", "L_PSL", "L_STSdp",
             "L_TE2a", "L_LIPd", "L_OFC", "L_IFJp", "L_IFJa", "L_PI", "L_45", "L_6d"]
    if args.all_areas:
        areas = sorted(twin)
    areas = [a for a in areas if a in twin]
    sev = [float(s) for s in args.severities.split(",")]
    if args.disorder == "stroke":
        cases = [(a, s, "stroke", seed) for a in areas for s in sev for seed in range(args.seeds)]
    else:
        # A disease profile sets its own damage map, so there is no area to vary: repeat over
        # severities and seeds instead, for the disease and for the healthy-helper what-if.
        cases = [(None, s, d, seed)
                 for d in (args.disorder, args.disorder + "_healthy_helper")
                 for s in sev for seed in range(args.seeds)]
    # Shuffle, so that a run stopped part way is still a FAIR sample across the whole twin range
    # rather than only the areas early in the alphabet.
    np.random.default_rng(5).shuffle(cases)
    if args.limit:
        cases = cases[: args.limit]

    global OUT
    if args.out:
        OUT = OUT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases: {len(areas)} areas x {len(sev)} severities x {args.seeds} seeds, "
          f"{args.workers} at a time", flush=True)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(one, cases), 1):
            rows.append(row)
            note = row.get("error", f"support {row.get('support', float('nan')):+.3f}")
            print(f"{i}/{len(cases)} {row['area'] or row['disorder']} sev {row['severity']} "
                  f"seed {row['seed']} {note}", flush=True)
            if i % 20 == 0 or i == len(cases):
                (OUT / "report.md").write_text(report(rows, twin), encoding="utf-8")

    keys = sorted({k for r in rows for k in r})
    with (OUT / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "report.md").write_text(report(rows, twin), encoding="utf-8")
    (OUT / "gradient.json").write_text(
        json.dumps(gradient_test([r for r in rows if "error" not in r], twin), indent=2), encoding="utf-8")
    print(f"wrote {OUT/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
