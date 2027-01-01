"""Which of our headline numbers survive resampling?

Every accuracy in results/reference/accuracy.md came from ONE split of the people into a training
and a testing half. With a small cohort that single number can be luck: a different split can give
a very different answer. This script re-runs each test over many PERSON-level splits and reports the
average with the spread, so a fragile result cannot be mistaken for a solid one.

Read the 95% range, not just the average. If it includes 0.5, the test cannot tell the two groups
apart reliably, whatever a single split happened to show.

Usage: python scripts/robustness.py [--repeats 60]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("results/reference")


def auc_over_splits(people, labels, repeats: int, seed: int = 11) -> dict:
    """Average AUC over repeated person-level 70/30 splits, with a shuffled-label control."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.vstack([np.asarray(p.profile, float) for p in people])
    y = np.asarray(labels, int)
    ids = np.array([p.id for p in people])
    uniq = sorted(set(ids))
    rng = np.random.default_rng(seed)
    aucs, shuffled = [], []
    for _ in range(repeats):
        order = list(rng.permutation(uniq))
        test_ids = set(order[: max(1, int(round(len(uniq) * 0.3)))])
        te = np.array([i in test_ids for i in ids])
        if len(set(y[~te])) < 2 or len(set(y[te])) < 2:
            continue

        def fit(target):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.1, max_iter=4000))
            m.fit(X[~te], target)
            return m

        aucs.append(roc_auc_score(y[te], fit(y[~te]).predict_proba(X[te])[:, 1]))
        shuffled.append(roc_auc_score(y[te], fit(rng.permutation(y[~te])).predict_proba(X[te])[:, 1]))
    if not aucs:
        return {"splits": 0}
    a = np.array(aucs)
    return {
        "splits": len(a), "auc_mean": float(a.mean()),
        "auc_low": float(np.percentile(a, 2.5)), "auc_high": float(np.percentile(a, 97.5)),
        "auc_worst": float(a.min()), "auc_best": float(a.max()),
        "shuffled_mean": float(np.mean(shuffled)),
        "beats_chance": bool(np.percentile(a, 2.5) > 0.5),
        "n_people": int(len(set(ids))), "n_positive": int(y.sum()),
    }


def main() -> int:
    import build_reference as B  # noqa: E402
    from evaluate_reference import _people  # noqa: E402

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=60)
    args = ap.parse_args()

    groups = _people()
    tests: dict[str, tuple] = {}

    healthy, stroke = groups["healthy"], groups["stroke"]
    if healthy and stroke:
        tests["stroke_vs_healthy (two studies: confounded)"] = (
            stroke + healthy, [1] * len(stroke) + [0] * len(healthy))
        scored = [p for p in stroke if p.score is not None and np.isfinite(p.score)]
        if len(scored) > 20:
            cut = float(np.median([p.score for p in scored]))
            tests["severe_vs_mild_within_stroke (no confound)"] = (
                scored, [1 if p.score <= cut else 0 for p in scored])

    mnd = groups.get("mnd") or []
    cases = [p for p in mnd if p.group == "mnd"]
    ctrls = [p for p in mnd if p.group != "mnd"]
    if cases and ctrls:
        tests["motor_neurone_vs_its_own_controls"] = (
            cases + ctrls, [1] * len(cases) + [0] * len(ctrls))

    mind = groups.get("mind") or []
    mci = [p for p in mind if p.group in ("mild_cognitive_impairment", "early_memory_trouble")]
    cn = [p for p in mind if p.group in ("cognitively_normal", "older_healthy")]
    if mci and cn:
        tests["early_memory_trouble_vs_same_age_healthy"] = (
            mci + cn, [1] * len(mci) + [0] * len(cn))

    alz = groups.get("alz") or []
    dem = [p for p in alz if p.group in ("dementia", "alzheimers", "frontotemporal")]
    well = [p for p in alz if p.group in ("healthy", "control")]
    if dem and well:
        tests["dementia_vs_healthy_from_EEG"] = (dem + well, [1] * len(dem) + [0] * len(well))
    ad = [p for p in alz if p.group == "alzheimers"]
    if ad and well:
        tests["alzheimers_vs_healthy_from_EEG"] = (ad + well, [1] * len(ad) + [0] * len(well))

    res = {}
    for name, (people, labels) in tests.items():
        print(f"running {name} ({len(people)} people)...", flush=True)
        res[name] = auc_over_splits(people, labels, args.repeats)
        print("   ", json.dumps(res[name]), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    L = ["# Which numbers survive resampling?", "",
         f"Each test re-run over {args.repeats} person-level 70/30 splits. The single number in",
         "`accuracy.md` is ONE of these splits. **Read the 95% range.** If it includes 0.5, the test",
         "cannot reliably tell the two groups apart, whatever one split happened to show.", "",
         "| Test | People | Mean AUC | 95% range | Worst split | Shuffled | Reliable? |",
         "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        if r.get("splits"):
            L.append(f"| {name} | {r['n_people']} | **{r['auc_mean']:.3f}** | "
                     f"{r['auc_low']:.2f} to {r['auc_high']:.2f} | {r['auc_worst']:.2f} | "
                     f"{r['shuffled_mean']:.3f} | {'YES' if r['beats_chance'] else '**NO**'} |")
    L += ["", "\"Reliable\" means the bottom of the 95% range stays above 0.5: even an unlucky split",
          "still separates the groups. A wide range on a small cohort is the normal, honest outcome -",
          "it says the cohort is too small to pin the number down, not that the idea is wrong.", "",
          "A result marked NO should not be quoted as a finding. It can be reported as",
          "\"too few people to tell\", which is a legitimate thing to say."]
    (OUT / "robustness.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT/'robustness.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
