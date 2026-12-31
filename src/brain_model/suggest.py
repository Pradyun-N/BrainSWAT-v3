"""THE SUGGESTION ENGINE: the tool's own answer, before the clinician touches a slider.

A **search over the two-hemisphere model, not a trained predictor**: every setting it offers is
really simulated, then run against the controls. Three passes:

  WHERE     each pre-screened healthy-side area, excited (+0.5) and calmed (-0.3), against practice alone
  HOW MUCH  the winning site at stimulation 0.25 / 0.5 / 1.0, crossed with the practice kinds
  WHEN      the whole plan started on different days (B: the golden period; A: how early detection pays)

Then the winner is run against standard care, today's standard target, no therapy at all, a control
scored on the SAME HOURS (see `R3-SIM-8`), and the split brain, keeping the full runs so the stage
timeline can be read off.

Measures (the owner's decision, 2026-12-30, `R3-SIM-7`): function KEPT, how many points of it the
other hemisphere supports, and how many points the job climbs back from its worst week. "Weeks to
the goal" is not used: with tissue repair off the job never returns to the goal.

Used by `scripts/suggest.py` (command line) and by the Brain SWAT v3 app (`scripts/swat3.py`).
Simulated tissue repair is OFF (`configs/retain.yaml`): nothing here heals anything.
"""
import numpy as np

from . import diseases
from .brain import steps_per_day
from .patient import deep_merge, patient_config, problem_card
from .planning import (candidate_targets, mode_label, rank_key, run_plans, standard_target, variant,
                       with_targets)
from .simulation.outcome import healthy_reference, run_patient, without_care
from .utils import load_config

# What the search may offer, per category.
A_MODES = ["physical", ["physical", "sleep_replay"], ["physical", "imagery"], ["imagery", "sleep_replay"]]
B_MODES = ["physical", ["physical", "imagery"], ["physical", "vns"], "bci", ["bci", "vns"],
           ["bci", "sleep_replay", "vns"]]
STRENGTHS = [0.25, 0.5, 1.0]
B_START_DAYS = [3, 7, 14, 30, 60, 90]
A_START_DAYS = [1, 30, 90]
MONTH = 30.0

# Which category a disease belongs to (R3-GRP-1). A: detect, then strengthen -- the damage comes from
# inside and creeps, so it can be caught early and the job defended. B: restore the connection -- the
# damage arrives at one moment from outside, the neurons live, the route to the limb is cut.
CATEGORY = {"alzheimers": "A", "parkinsons": "A", "als": "A",
            "stroke": "B", "tbi": "B", "tumor": "B", "ms": "B"}


def category_of(disorder: str) -> str | None:
    return CATEGORY.get(str(disorder).lower())


def improvement(r: dict) -> float:
    """How much the job CLIMBS BACK from its worst week, in points.

    Tissue repair is off, so this is not healing: it is the undamaged tissue and the corpus callosum
    taking the job back on after the damage has done its worst.
    """
    return round((r["final_function"] - r.get("lowest_function", r["final_function"])) * 100, 1)


def plan_rank(category: str):
    """Rank on the most function KEPT, then the least bad worst week.

    The climb back is REPORTED, not ranked: a plan that crashes and recovers to the same place as
    one that never fell is not the better plan. 'Weeks to the goal' decides nothing with repair off,
    so it is only used for `category="with-repair"`, where the old behaviour is kept.
    """
    if category == "with-repair":
        return rank_key
    return lambda r: (-r["final_function"], -r.get("lowest_function", 0.0))


def build_config(disease: str | None = None, patient: dict | None = None, severity: float | None = None,
                 days: int | None = None, config: str = "configs/hcp_refined.yaml",
                 care_file: str = "configs/care.yaml") -> tuple[dict, dict, dict, dict]:
    """(model config, care settings, the patient's damage map, the disease profile)."""
    care = deep_merge(load_config(care_file), load_config("configs/retain.yaml"))
    if patient is None:
        profile = diseases.get(disease)
        if profile is None:
            raise ValueError(f"no disease profile named '{disease}'")
        patient = diseases.make_patient(profile, severity=severity)
    else:
        profile = diseases.get(patient.get("disorder", "stroke")) or {}
    # patient_config merges the profile's own config, jobs, engine and job.
    cfg = patient_config(load_config(config), care, patient)
    if days:   # the profile's care.days would otherwise win
        spd = steps_per_day(cfg)
        cfg["care"]["days"] = int(days)
        cfg["steps"] = int((cfg["care"]["onset_day"] + int(days)) * spd)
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


def search_plan(cfg: dict, care: dict, profile: dict, category: str, k: int = 12, workers: int = 2,
                quick: bool = False, progress=None) -> dict:
    """The whole three-pass search plus the comparison. Returns the JSON the app and the CLI use."""
    say = progress or (lambda *_: None)
    card = problem_card(cfg)
    rank = plan_rank(category)
    k = 6 if quick else k
    modes = (A_MODES if category == "A" else B_MODES)[: 2 if quick else None]
    strengths = [0.5, 1.0] if quick else STRENGTHS

    # 1. WHERE on the healthy side.
    cands = candidate_targets(cfg, k)
    jobs = [("practice only, no stimulation", "none", cfg)]
    for area in cands:
        for s in (0.5, -0.3):
            jobs.append((f"{area} {s:+}", "candidate", with_targets(cfg, [{"area": area, "strength": s}])))
    say("where", f"{len(jobs)} runs over {len(cands)} healthy-side areas")
    where_rows = run_plans(jobs, workers)
    best_where = sorted([r for r in where_rows if r["kind"] == "candidate"], key=rank)[0]
    area, strength = best_where["targets"].rsplit(" ", 1)
    targets = [{"area": area, "strength": float(strength)}]
    say("where", f"best: {area} {float(strength):+.2f}")

    # 2. HOW MUCH: practice x stimulation strength.
    jobs = []
    for mode in modes:
        base = variant(cfg, therapy={"mode": mode})
        jobs.append((f"{mode_label(mode)}, no stimulation", "dose", base))
        for s in strengths:
            scaled = [{"area": t["area"], "strength": float(s if t["strength"] > 0 else -0.6 * s)} for t in targets]
            jobs.append((f"{mode_label(mode)} + stimulation {s:.2f}", "dose", with_targets(base, scaled)))
    say("dose", f"{len(jobs)} practice x strength combinations")
    dose_rows = run_plans(jobs, workers)
    plans = {j[0]: j[2] for j in jobs}
    best_dose = sorted(dose_rows, key=rank)[0]
    best_plan = plans[best_dose["plan"]]
    say("dose", f"best: {best_dose['plan']}")

    # 3. WHEN.
    days = (B_START_DAYS if category == "B" else A_START_DAYS)[: 3 if quick else None]
    time_jobs = [(f"start day {d}", "timing",
                  variant(best_plan, therapy={"start_day": d}, stimulation={"start_day": d})) for d in days]
    say("when", f"starting on days {days}")
    time_rows = run_plans(time_jobs, workers)
    best_time = sorted(time_rows, key=rank)[0]
    start_day = int(best_time["plan"].rsplit(" ", 1)[1])
    suggested = variant(best_plan, therapy={"start_day": start_day}, stimulation={"start_day": start_day})

    # What is recommended is what the winning plan really does: pass 2 rescales the strength, and
    # "no stimulation" can win, in which case there is no target at all.
    final_targets = [{"area": t["area"], "strength": float(t["strength"])}
                     for t in suggested.get("stimulation", {}).get("targets", [])]

    # 4. WHAT IT BUYS.
    std = standard_target(cfg, care)
    compare = {
        "suggested": suggested,
        "standard_care": variant(cfg, therapy={"mode": "physical"}),
        # THE FAIR CONTROL (R3-SIM-8): function is scored only on hours with no practice and no
        # recent practice, so a plan WITH practice is scored on fewer hours than one without. This
        # control goes through the same practice hours with no input at all, so the hours match.
        "no_plan_same_hours": variant(cfg, therapy={"mode": "physical", "strength": 0.0},
                                      stimulation={"targets": []}),
        "standard_target": with_targets(variant(cfg, therapy={"mode": "physical"}),
                                        [{"area": std["area"], "strength": std["strength"]}]),
        "no_plan": without_care(cfg),
        "split_brain": variant(suggested, corpus_callosum={"strength": 0.0}),
    }
    say("compare", "the suggestion against standard care, no plan and the split brain")
    results = {}
    for key, plan in compare.items():
        m, stages = stage_days(cfg, profile, plan)
        results[key] = {"final_function": m["final_function"], "lowest_function": m["lowest_function"],
                        "improvement_points": improvement(m), "weeks_to_goal": m["weeks_to_goal"],
                        "physical_reps_to_goal": m["physical_reps_to_goal"],
                        "weekly_function": m["weekly_function"], "stage_day": stages}
        say("compare", f"{key}: kept {m['final_function'] * 100:.1f}%, climb back {improvement(m):+.1f}")

    rec, ref = results["suggested"], results["no_plan_same_hours"]
    split = results["split_brain"]
    bought = {"months_later_per_stage": months_later(rec["stage_day"], ref["stage_day"]),
              "function_kept_percent": round(rec["final_function"] * 100, 1),
              "function_kept_points_vs_no_plan_same_hours": round((rec["final_function"] - ref["final_function"]) * 100, 1),
              "function_kept_points_vs_no_therapy_at_all": round(
                  (rec["final_function"] - results["no_plan"]["final_function"]) * 100, 1),
              "vs_standard_care_points": round((rec["final_function"] - results["standard_care"]["final_function"]) * 100, 1),
              "help_from_the_other_side_points": round((rec["final_function"] - split["final_function"]) * 100, 1),
              "improvement_points": rec["improvement_points"],
              "improvement_points_vs_no_plan_same_hours": round(rec["improvement_points"] - ref["improvement_points"], 1),
              "improvement_from_the_other_side_points": round(rec["improvement_points"] - split["improvement_points"], 1),
              "worst_week_percent": round(rec["lowest_function"] * 100, 1),
              "note_on_the_controls": ("'no plan, same hours' is the fair comparison: it loses the same "
                                       "practice hours from the score. 'no therapy at all' is scored on "
                                       "every hour, which flatters it by about 2 points.")}
    if rec["weeks_to_goal"] and results["standard_care"]["weeks_to_goal"]:
        bought["weeks_sooner_than_standard_care"] = results["standard_care"]["weeks_to_goal"] - rec["weeks_to_goal"]
    nums = [v for v in bought["months_later_per_stage"].values() if isinstance(v, (int, float))]
    bought["months_later_overall"] = round(float(np.mean(nums)), 2) if nums else None

    return {"label": "MODEL", "category": category, "patient": card, "days_simulated": cfg["care"]["days"],
            "suggestion": {"targets": final_targets, "practice": suggested["therapy"]["mode"],
                           "stimulation_strength": final_targets[0]["strength"] if final_targets else 0.0,
                           "start_day": start_day, "plan_text": best_dose["plan"],
                           "standard_target_today": std},
            "what_it_buys": bought, "compared": results,
            "search": {"where": sorted(where_rows, key=rank), "dose": sorted(dose_rows, key=rank),
                       "when": time_rows},
            "honesty": ["Every number is this model's prediction under the assumptions in docs/factors.md.",
                        "Simulated tissue repair is off: the output is function KEPT, not healing.",
                        "The split-brain row is the control: it shows how much came from the other side.",
                        "Stimulating the healthy side to slow Alzheimer's is this project's proposal, "
                        "not established treatment."]}
