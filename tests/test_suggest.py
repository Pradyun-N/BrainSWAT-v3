"""The suggestion search (scripts/suggest.py): its ranking and its "what it buys" arithmetic.

The search itself runs the full simulation, which is far too slow for a test, so these check the
parts that decide WHAT is recommended and WHAT is reported, with rows made by hand.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _suggest():
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("suggest", ROOT / "scripts" / "suggest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(**kw):
    base = {"final_function": 0.5, "lowest_function": 0.2, "weeks_to_goal": None,
            "physical_reps_to_goal": None}
    return {**base, **kw}


def test_category_a_prefers_the_most_function_kept():
    """A has no 'goal week': the best plan is the one that keeps the most function."""
    s = _suggest()
    rank = s.plan_rank("A")
    rows = [row(final_function=0.41), row(final_function=0.52), row(final_function=0.47)]
    assert sorted(rows, key=rank)[0]["final_function"] == 0.52


def test_category_a_breaks_ties_on_the_worst_week():
    s = _suggest()
    rank = s.plan_rank("A")
    rows = [row(final_function=0.5, lowest_function=0.10), row(final_function=0.5, lowest_function=0.31)]
    assert sorted(rows, key=rank)[0]["lowest_function"] == 0.31


def test_category_b_prefers_reaching_the_goal_soonest():
    """B keeps the project's existing ranking: the goal reached first wins."""
    s = _suggest()
    rank = s.plan_rank("B")
    slow = row(weeks_to_goal=20, physical_reps_to_goal=60000.0, final_function=0.9)
    fast = row(weeks_to_goal=11, physical_reps_to_goal=30000.0, final_function=0.8)
    never = row(weeks_to_goal=None, final_function=0.95)
    assert sorted([slow, never, fast], key=rank)[0] is fast
    assert sorted([slow, never, fast], key=rank)[-1] is never


def test_months_later_is_positive_when_the_stage_is_reached_later():
    s = _suggest()
    out = s.months_later({"Braak I-II": 120.0, "Braak III-IV": 300.0},
                         {"Braak I-II": 90.0, "Braak III-IV": 240.0})
    assert out["Braak I-II"] == 1.0            # 30 days later
    assert out["Braak III-IV"] == 2.0          # 60 days later


def test_a_stage_the_plan_never_reaches_is_said_so_not_scored():
    """Never reaching a stage inside the run is not turned into a number of months."""
    s = _suggest()
    out = s.months_later({"Braak V": None}, {"Braak V": 400.0})
    assert out["Braak V"] == "not reached inside the run"


def test_a_stage_missing_from_the_control_is_left_out():
    s = _suggest()
    assert s.months_later({"Braak VI": 500.0}, {}) == {}
