"""How much function is KEPT after damage, and how much of it does the other hemisphere support?

One case = (settings file, damaged area, severity, disorder, seed), run twice with the same noise:
  retained         the job's strength in the last two weeks, connected brain (1 = as before the damage)
  retained_split   the same with the corpus callosum cut (the control)
  support          retained - retained_split: what the other hemisphere contributes
Simulated tissue repair and therapy are switched off (configs/retain.yaml), so nothing here is healing.
"""
from functools import lru_cache

from .patient import deep_merge, patient_config, patient_from_area
from .planning import variant
from .simulation.outcome import healthy_reference, run_patient
from .utils import load_config


@lru_cache(maxsize=4)
def _configs(base: str) -> tuple[dict, dict]:
    care = deep_merge(load_config("configs/care.yaml"), load_config("configs/retain.yaml"))
    return load_config(base), deep_merge(care, {"therapy": {"mode": "none"}, "stimulation": {"targets": []}})


def patient_pair(base: str, patient: dict, seed: int, function: str | None = None) -> dict:
    b, care = _configs(base)
    if function:
        care = deep_merge(care, {"therapy": {"function": function}})
    cfg = variant(patient_config(b, care, patient), seed=int(seed))
    m, _ = run_patient(cfg, healthy_reference(cfg))
    cut = variant(cfg, corpus_callosum={"strength": 0.0})
    s, _ = run_patient(cut, healthy_reference(cut))
    return {"job": cfg["therapy"]["function"], "retained": m["final_function"], "retained_split": s["final_function"],
            "support": m["final_function"] - s["final_function"], "lowest": m["lowest_function"],
            "weekly": m["weekly_function"], "weekly_split": s["weekly_function"]}


def case_key(case: tuple) -> str:
    return "|".join(str(c) for c in case)


def run_case(case: tuple) -> dict:
    base, area, severity, disorder, seed = case
    row = {"key": case_key(case), "config": base, "area": area, "severity": severity, "disorder": disorder, "seed": seed}
    try:
        return {**row, **patient_pair(base, patient_from_area(area, severity, disorder), seed)}
    except Exception as e:  # noqa: BLE001 - record it and keep going
        return {**row, "error": f"{type(e).__name__}: {e}"}
