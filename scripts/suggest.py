"""SUGGEST: the tool's own answer, before the doctor touches a slider.

    python scripts/suggest.py --category A --workers 3          # detect, then strengthen (Alzheimer's)
    python scripts/suggest.py --category B --patient configs/patients/left_6d_stroke.yaml

Category A (R3-GRP-2, "detect then strengthen"): how much function the patient KEEPS, and how much
    later each Braak stage is reached, when the healthy side is stimulated -- against no plan,
    standard care (memory training) and the split brain (control).
Category B (R3-GRP-3, "restore the connection"): where to stimulate on the healthy side, how strongly,
    with which practice and from which day, to KEEP the most function -- and to climb back the most
    from the worst week -- against the same controls.

The answer is a SEARCH over the two-hemisphere model, not a trained predictor: every setting offered
is really simulated, and each one is compared with the controls. Output is one JSON the interface
reads (results/suggest/<name>/suggestion.json), with `label: "MODEL"` on every number.
Simulated tissue repair is OFF (configs/retain.yaml): nothing here heals anything.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from brain_model import diseases  # noqa: E402
from brain_model.brain import steps_per_day  # noqa: E402
from brain_model.patient import deep_merge, load_patient, patient_config, problem_card  # noqa: E402
from brain_model.planning import (candidate_targets, mode_label, rank_key, run_plans,  # noqa: E402
                                  standard_target, variant, with_targets)
from brain_model.simulation.outcome import healthy_reference, run_patient, without_care  # noqa: E402
from brain_model.utils import load_config  # noqa: E402

# What the doctor may change, and what the search is allowed to offer.
A_MODES = ["physical", ["physical", "sleep_replay"], ["physical", "imagery"], ["imagery", "sleep_replay"]]
B_MODES = ["physical", ["physical", "imagery"], ["physical", "vns"], "bci", ["bci", "vns"],
           ["bci", "sleep_replay", "vns"]]
STRENGTHS = [0.25, 0.5, 1.0]
B_START_DAYS = [3, 7, 14, 30, 60, 90]
MONTH = 30.0


def improvement(r: dict) -> float:
    """How much the job CLIMBS BACK from its worst week, in points (owner's decision, 2026-12-30).

    Simulated tissue repair is off, so this is not healing: it is the undamaged tissue and the
    corpus callosum taking the job back on after the damage has done its worst.
    """
    return round((r["final_function"] - r.get("lowest_function", r["final_function"])) * 100, 1)


def plan_rank(category: str):
    """Both categories are ranked on what the owner asked for on 2026-12-30: the most function KEPT,
    then the least bad worst week. The climb back from the worst week is REPORTED, not ranked: a plan
    that crashes and recovers to the same place as one that never fell is not the better plan.

    'Weeks to the goal' is deliberately NOT used. With tissue repair off (configs/retain.yaml) the
    job never climbs back to the goal, so every plan ties at 'never reached' and the ranking would
    be decided by nothing. The old rank_key is kept for runs made with repair switched on.
    """
    if category == "with-repair":
        return rank_key
    return lambda r: (-r["final_function"], -r.get("lowest_function", 0.0))


def build_config(args) -> tuple[dict, dict, dict]:
    """(model config, the care settings used, the patient's damage map)."""
    care = deep_merge(load_config(args.care), load_config("configs/retain.yaml"))
    if args.days:
        care = deep_merge(care, {"care": {"days": int(args.days)}})
    base = load_config(args.config)
    if args.patient:
        patient = load_patient(args.patient)
        profile = diseases.get(patient.get("disorder", "stroke")) or {}
    else:
        profile = diseases.get(args.disease)
        if profile is None:
            raise SystemExit(f"no disease profile named '{args.disease}'")
        patient = diseases.make_patient(profile, severity=args.severity)
    # patient_config already merges the profile's own config, jobs, engine and job.
    cfg = patient_config(base, care, patient)
    if args.days:   # the profile's care.days would otherwise win
        spd = steps_per_day(cfg)
        cfg["care"]["days"] = int(args.days)
        cfg["steps"] = int((cfg["care"]["onset_day"] + int(args.days)) * spd)
        cfg["frame_stride"] = max(cfg.get("frame_stride", 4), spd // 2, cfg["steps"] // 300)
    return cfg, care, patient, profile


def stage_days(cfg: dict, profile: dict, plan: dict) -> tuple[dict, dict]:
    """Run one plan keeping the full run, and read off when each named stage is reached."""
    m, run = run_patient(plan, healthy_reference(plan))
    stages = {s["stage"]: s["day"] for s in diseases.stage_timeline(run, cfg, profile)} if profile else {}
    return m, stages


def months_later(plan_stages: dict, ref_stages: dict) -> dict:
    """How much later each stage is reached than without the plan (positive = later = better)."""
    out = {}
    for name, day in plan_stages.items():
        ref = ref_stages.get(name)
        if day is None and ref is not None:
            out[name] = "not reached inside the run"
        elif day is not None and ref is not None:
            out[name] = round((day - ref) / MONTH, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=["A", "B"], required=True)
    ap.add_argument("--patient", default=None, help="a patient yaml (category B)")
    ap.add_argument("--disease", default=None, help="a disease profile name (default: alzheimers for A, stroke for B)")
    ap.add_argument("--severity", type=float, default=None)
    ap.add_argument("--days", type=int, default=None, help="how many days to simulate")
    ap.add_argument("--config", default="configs/hcp_refined.yaml")
    ap.add_argument("--care", default="configs/care.yaml")
    ap.add_argument("--k", type=int, default=12, help="healthy-side areas to try")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.disease and not args.patient:
        args.disease = "alzheimers" if args.category == "A" else "stroke"

    cfg, care, patient, profile = build_config(args)
    card = problem_card(cfg)
    name = args.patient and Path(args.patient).stem or f"{args.category}_{args.disease}"
    out_dir = Path(args.out or f"results/suggest/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rank = plan_rank(args.category)
    k = 6 if args.quick else args.k
    modes = (A_MODES if args.category == "A" else B_MODES)[: 2 if args.quick else None]
    strengths = [0.5, 1.0] if args.quick else STRENGTHS

    print(f"PATIENT   {card['name']}: {card['disorder']}, {card['damaged_hemisphere']} side, "
          f"epicentre {card['epicentre']}, job '{card['trained_job']}', "
          f"{cfg['care']['days']} days simulated", flush=True)

    # 1. WHERE on the healthy side. Every candidate is simulated with the patient's own practice.
    cands = candidate_targets(cfg, k)
    jobs = [("practice only, no stimulation", "none", cfg)]
    for area in cands:
        for s in (0.5, -0.3):
            jobs.append((f"{area} {s:+}", "candidate", with_targets(cfg, [{"area": area, "strength": s}])))
    print(f"WHERE     {len(jobs)} runs over {len(cands)} healthy-side areas ...", flush=True)
    where_rows = run_plans(jobs, args.workers)
    best_where = sorted([r for r in where_rows if r["kind"] == "candidate"], key=rank)[0]
    area, strength = best_where["targets"].rsplit(" ", 1)
    targets = [{"area": area, "strength": float(strength)}]
    print(f"          best: {area} {float(strength):+.2f}", flush=True)

    # 2. HOW MUCH: practice x stimulation strength.
    jobs, plans = [], {}
    for mode in modes:
        base = variant(cfg, therapy={"mode": mode})
        jobs.append((f"{mode_label(mode)}, no stimulation", "dose", base))
        for s in strengths:
            scaled = [{"area": t["area"], "strength": float(s if t["strength"] > 0 else -0.6 * s)} for t in targets]
            jobs.append((f"{mode_label(mode)} + stimulation {s:.2f}", "dose", with_targets(base, scaled)))
    print(f"HOW MUCH  {len(jobs)} practice x strength combinations ...", flush=True)
    dose_rows = run_plans(jobs, args.workers)
    plans = {j[0]: j[2] for j in jobs}
    best_dose = sorted(dose_rows, key=rank)[0]
    best_plan = plans[best_dose["plan"]]
    print(f"          best: {best_dose['plan']}", flush=True)

    # 3. WHEN (category B: the golden period; category A: how early detection pays off).
    days = B_START_DAYS[: 3 if args.quick else None] if args.category == "B" else [1, 30, 90]
    time_jobs = [(f"start day {d}", "timing",
                  variant(best_plan, therapy={"start_day": d}, stimulation={"start_day": d})) for d in days]
    print(f"WHEN      starting on days {days} ...", flush=True)
    time_rows = run_plans(time_jobs, args.workers)
    best_time = sorted(time_rows, key=rank)[0]
    start_day = int(best_time["plan"].rsplit(" ", 1)[1])
    suggested = variant(best_plan, therapy={"start_day": start_day}, stimulation={"start_day": start_day})

    # 4. WHAT IT BUYS: the suggestion against the controls, with the full runs kept.
    std = standard_target(cfg, care)
    compare = {
        "suggested": suggested,
        "standard_care": variant(cfg, therapy={"mode": "physical"}),
        # THE FAIR CONTROL (found 2026-12-30). Function is scored only on hours with no practice and
        # no recent practice, so a plan WITH practice is scored on fewer, differently placed hours
        # than a plan without it. Measured penalty: about 2 points, and it is still there when the
        # practice input is turned down to zero, so it is the scoring mask, not the practice.
        # This control goes through the same practice hours with no input at all, so it loses exactly
        # the same hours from the score and can be compared with the suggestion honestly.
        "no_plan_same_hours": variant(cfg, therapy={"mode": "physical", "strength": 0.0},
                                      stimulation={"targets": []}),
        "standard_target": with_targets(variant(cfg, therapy={"mode": "physical"}),
                                        [{"area": std["area"], "strength": std["strength"]}]),
        "no_plan": without_care(cfg),
        "split_brain": variant(suggested, corpus_callosum={"strength": 0.0}),
    }
    print("WHAT IT   comparing the suggestion with standard care, no plan and the split brain ...", flush=True)
    results = {}
    for key, plan in compare.items():
        m, stages = stage_days(cfg, profile, plan)
        results[key] = {"final_function": m["final_function"], "lowest_function": m["lowest_function"],
                        "improvement_points": improvement(m),
                        "weeks_to_goal": m["weeks_to_goal"],
                        "physical_reps_to_goal": m["physical_reps_to_goal"],
                        "weekly_function": m["weekly_function"], "stage_day": stages}
        print(f"          {key:16s} kept {m['final_function'] * 100:5.1f}%  "
              f"worst week {m['lowest_function'] * 100:5.1f}%  "
              f"climb back {improvement(m):+5.1f} points", flush=True)

    rec, ref = results["suggested"], results["no_plan_same_hours"]
    # The three measures the owner asked for on 2026-12-30: function KEPT, how much of it the other
    # side supports, and how much the job climbs back from its worst week.
    bought = {"months_later_per_stage": months_later(rec["stage_day"], ref["stage_day"]),
              "function_kept_percent": round(rec["final_function"] * 100, 1),
              "function_kept_points_vs_no_plan_same_hours": round((rec["final_function"] - ref["final_function"]) * 100, 1),
              "vs_standard_care_points": round((rec["final_function"] - results["standard_care"]["final_function"]) * 100, 1),
              "help_from_the_other_side_points": round((rec["final_function"] - results["split_brain"]["final_function"]) * 100, 1),
              "improvement_points": rec["improvement_points"],
              "improvement_points_vs_no_plan_same_hours": round(rec["improvement_points"] - ref["improvement_points"], 1),
              "improvement_from_the_other_side_points": round(rec["improvement_points"] - results["split_brain"]["improvement_points"], 1),
              "worst_week_percent": round(rec["lowest_function"] * 100, 1),
              "function_kept_points_vs_no_therapy_at_all": round(
                  (rec["final_function"] - results["no_plan"]["final_function"]) * 100, 1),
              "note_on_the_controls": ("'no plan, same hours' is the fair comparison: it loses the same "
                                       "practice hours from the score. 'no therapy at all' is scored on "
                                       "every hour, which flatters it by about 2 points.")}
    if rec["weeks_to_goal"] and results["standard_care"]["weeks_to_goal"]:
        bought["weeks_sooner_than_standard_care"] = results["standard_care"]["weeks_to_goal"] - rec["weeks_to_goal"]
    else:
        bought["weeks_to_goal"] = ("not used: with tissue repair off the job never returns to the goal, "
                                   "so no plan reaches it and the measure says nothing")
    nums = [v for v in bought["months_later_per_stage"].values() if isinstance(v, (int, float))]
    bought["months_later_overall"] = round(float(np.mean(nums)), 2) if nums else None

    out = {"label": "MODEL", "category": args.category, "patient": card, "days_simulated": cfg["care"]["days"],
           "suggestion": {"targets": targets, "practice": suggested["therapy"]["mode"],
                          "stimulation_strength": float(targets[0]["strength"]),
                          "start_day": start_day, "plan_text": best_dose["plan"],
                          "standard_target_today": std},
           "what_it_buys": bought, "compared": results,
           "search": {"where": sorted(where_rows, key=rank), "dose": sorted(dose_rows, key=rank), "when": time_rows},
           "honesty": ["Every number is this model's prediction under the assumptions in docs/factors.md.",
                       "Simulated tissue repair is off: the output is function KEPT, not healing.",
                       "The split-brain row is the control: it shows how much came from the other side.",
                       "Stimulating the healthy side to slow Alzheimer's is this project's proposal, "
                       "not established treatment."]}
    (out_dir / "suggestion.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\nSUGGESTED {best_dose['plan']}, on {area} {float(strength):+.2f}, from day {start_day}")
    print(f"KEEPS     {bought['function_kept_percent']:.1f}% of the job "
          f"({bought['function_kept_points_vs_no_plan']:+.1f} vs no plan, "
          f"{bought['help_from_the_other_side_points']:+.1f} of it from the other side)")
    print(f"IMPROVES  {bought['improvement_points']:+.1f} points back from the worst week "
          f"({bought['improvement_points_vs_no_plan']:+.1f} vs no plan, "
          f"{bought['improvement_from_the_other_side_points']:+.1f} of it from the other side)")
    if bought['months_later_overall'] is not None:
        print(f"DELAYS    {bought['months_later_overall']} months per Braak stage")
    print(f"Saved {out_dir / 'suggestion.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
