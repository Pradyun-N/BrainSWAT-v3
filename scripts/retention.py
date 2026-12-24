"""Retained function after damage at every one of the 360 areas: simulate, summarise, and train a predictor.

    python scripts/retention.py --quick     # a check (about a minute)
    python scripts/retention.py             # everything (hours; resumable)

360 areas x 3 severities x 2 disorders x seeds x 2 settings files (the original and the refined model), each with a
connected and a split brain. Then a predictor (gradient-boosted trees) learns retained function and the other side's
support from REAL properties of each area. Whole twin PAIRS are held out: an area and its twin never sit on both sides
of the test. Output: results/retention/ (rows.jsonl, summary.md, areas.csv, model.joblib). The frozen files
data/processed/help_model.joblib and results/help_dataset/ are never touched.
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402

from brain_model.hcp import load_hcp_brain  # noqa: E402
from brain_model.help_atlas import bootstrap_ci  # noqa: E402
from brain_model.retention import case_key, run_case  # noqa: E402
from brain_model.utils.speed import full_speed  # noqa: E402

full_speed()   # also runs in every worker process, which imports this file again

SEV, DIS = (0.3, 0.6, 0.9), ("stroke", "tumor")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 6)))
    args = ap.parse_args()
    out = ROOT / "results" / ("retention_check" if args.quick else "retention")
    out.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in load_hcp_brain().names]
    bases = [c for c in ("configs/hcp.yaml", "configs/hcp_refined.yaml") if Path(c).exists()]
    if args.quick:
        names, args.seeds = names[::30], 1
    cases = [(b, a, s, d, k) for k in range(1, args.seeds + 1) for b in bases for a in names for s in SEV for d in DIS]
    path, rows = out / "rows.jsonl", []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                        # a line cut off by a shutdown: that case is run again
    have = {r["key"] for r in rows}
    todo = [c for c in cases if case_key(c) not in have]
    print(f"{len(cases)} cases, {len(todo)} to do, {args.workers} processes", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(path, "a", encoding="utf-8") as fh:
        for i, r in enumerate(pool.imap_unordered(run_case, todo, chunksize=2), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
            if i % 100 == 0 or i == len(todo):
                v = i / (time.time() - t0)
                print(f"  {i}/{len(todo)} ({v:.2f}/s, {(len(todo) - i) / v / 60:.0f} min left)", flush=True)
    summarise(rows, bases, out)
    return 0


def summarise(rows, bases, out):
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    lines = ["# Function kept after damage, and what the other hemisphere contributes (simulated)", "",
             f"{len(rows)} simulated cases ({len(bad)} failed). No tissue repair and no therapy: this is retained function, not healing.", "",
             "| Model | Damaged side | Severity | Kept, connected | Kept, split brain | Other side's support (95% interval over areas) |",
             "|---|---|---|---|---|---|"]
    area_rows = []
    for b in bases:
        rb = [r for r in rows if r["config"] == b]
        for side, nm in (("L_", "left"), ("R_", "right")):
            for s in SEV:
                q = [r for r in rb if r["area"].startswith(side) and r["severity"] == s]
                if not q:
                    continue
                per = {}
                for r in q:
                    per.setdefault(r["area"], []).append(r["support"] * 100)
                m, lo, hi = bootstrap_ci([np.mean(v) for v in per.values()])
                lines.append(f"| {Path(b).stem} | {nm} | {s} | {100 * np.mean([r['retained'] for r in q]):.1f}% | "
                             f"{100 * np.mean([r['retained_split'] for r in q]):.1f}% | {m:+.1f} points ({lo:+.1f} to {hi:+.1f}) |")
        for a in sorted({r["area"] for r in rb}):
            q = [r for r in rb if r["area"] == a]
            area_rows.append([Path(b).stem, a, *(round(100 * float(np.mean([r[k] for r in q])), 2)
                                                for k in ("retained", "retained_split", "support"))])
    with open(out / "areas.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["model", "area", "kept_connected_pct", "kept_split_pct", "support_points"], *area_rows])
    lines += train([r for r in rows if r["config"] == bases[-1]], out, Path(bases[-1]).stem)
    lines += ["", "Limits: simulated patients on a group-average brain. The predictor learns the SIMULATION, so its scores say how",
              "well it copies the model, not how well it predicts real people. See results/arc/summary.md for real patients."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def train(rows, out, model_name) -> list[str]:
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold

    from brain_model.help_model import area_features
    F = area_features()
    ix = {n: i for i, n in enumerate(F.names)}
    X = np.array([np.r_[F.table[ix[r["area"]]], r["severity"], r["disorder"] == "tumor"] for r in rows], float)
    cols = F.columns + ["severity", "tumor"]
    g = np.array([r["area"][2:] for r in rows])             # an area and its twin always stay together
    basic = [cols.index(c) for c in ("severity", "tumor", "right_side")]
    res, models = ["", f"## Predictor (trained on the {model_name} model; whole twin pairs held out)", "",
                   "| Predicts | R² | R² from severity, disorder and side only | Typical error |", "|---|---|---|---|"], {}
    folds = min(5, len(set(g)))
    for k in ("retained", "support"):
        y = np.array([r[k] for r in rows]) * 100
        mk = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)  # noqa: E731
        o, o2 = np.zeros(len(y)), np.zeros(len(y))
        for a, b in GroupKFold(folds).split(X, groups=g):
            o[b], o2[b] = mk().fit(X[a], y[a]).predict(X[b]), mk().fit(X[a][:, basic], y[a]).predict(X[b][:, basic])
        models[k] = mk().fit(X, y)
        res.append(f"| {'function kept' if k == 'retained' else 'support from the other side'} | {r2_score(y, o):.3f} | "
                   f"{r2_score(y, o2):.3f} | {mean_absolute_error(y, o):.1f} points |")
    joblib.dump({"models": models, "columns": cols, "trained_on": f"simulated patients, {model_name}"}, out / "model.joblib")
    return res


if __name__ == "__main__":
    sys.exit(main())
