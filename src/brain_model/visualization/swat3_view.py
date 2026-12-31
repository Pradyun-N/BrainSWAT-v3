"""Payload and page for the BRAIN SWAT v3 app (`scripts/swat3.py`), the clinician-facing tool.

A separate application from `scripts/explore.py`: that one stays exactly as it is. This one is built
to the v3 mock-up -- one screen, the disease CATEGORY chosen in the header (A: detect then
strengthen, B: restore the connection), the two hemispheres always on screen, and the four steps
(identify, evaluate, predict and simulate, recommend) as tabs along the bottom.

It is the existing Brain SWAT viewer page with a v3 layer on top: the same meshes, the same 360
Glasser areas, the same 827 bridge fibres, the same time play, network view and function chart. The
run data comes from the same `CareService` the viewer uses, so nothing of it is lost.
"""
from pathlib import Path

import numpy as np

from ..diseases import profiles
from ..suggest import CATEGORY, category_of


TEMPLATE = Path(__file__).with_name("swat3_template.html")

CATEGORY_TEXT = {
    "A": {"key": "A", "name": "Detect, then strengthen",
          "plain": "The damage starts inside and creeps. It can be caught early, and the job it "
                   "threatens can be defended before it is lost.",
          "cannot": "No new neurons are made. What the plan can do is strengthen the areas that are "
                    "still working, including the healthy twin on the other side.",
          "measure": "Function kept, and how much of it the other hemisphere supports."},
    "B": {"key": "B", "name": "Restore the connection",
          "plain": "The damage arrives in one moment from outside. There is no early warning, but "
                   "the neurons are alive: the route from them to the limb is what was cut.",
          "cannot": "The plan does not regrow dead tissue. It works on the route: which healthy-side "
                    "areas can carry the job, and how to get them to carry it.",
          "measure": "Function kept, how much of it the other hemisphere supports, and how much the "
                     "job climbs back from its worst week."},
}


def categories() -> list[dict]:
    """The two categories, each with the diseases that belong to it."""
    out = []
    all_profiles = profiles()
    for key in ("A", "B"):
        diseases = [{"name": p["name"], "tab": p.get("tab") or p["name"], "icon": p.get("icon", ""),
                     "severity": float(p.get("severity", 0.9)), "job": p.get("job"),
                     "stages": [s["name"] for s in (p.get("stages") or [])],
                     "sources": len(p.get("sources") or [])}
                    for p in all_profiles.values() if category_of(p["name"]) == key]
        out.append({**CATEGORY_TEXT[key], "diseases": sorted(diseases, key=lambda d: d["tab"])})
    return out


def uncategorised() -> list[str]:
    """Diseases in the registry that belong to neither category (shown nowhere; listed for honesty)."""
    return sorted(p["name"] for p in profiles().values() if p["name"] not in CATEGORY)


def bridge_helpers(cfg: dict, k: int = 6) -> list[dict]:
    """The healthy-side areas best placed to carry the damaged job, and which areas they reach.

    Straight from the model's own wiring: the real callosal route into the damaged side (plus the
    matching-area link), weighted by how damaged each receiving area is. These are the pathways the
    app draws between the hemispheres, so the picture is the model's, not a drawing.
    """
    from ..brain import Brain
    brain = Brain(cfg, with_lesion=True)
    brain.lesion._start()
    damaged = brain.left if cfg["lesion"]["hemisphere"] == "left" else brain.right
    healthy = brain.right if damaged is brain.left else brain.left
    route = brain.callosum.into_left_wiring if damaged is brain.left else brain.callosum.into_right_wiring
    n = len(damaged.x)
    C = np.eye(n) if route is None else route.copy()
    direct = C.copy()
    C = C + 0.5 * np.eye(n) * (C[C > 0].mean() if (C > 0).any() else 1.0)
    reach = damaged.damage @ (C + 0.5 * (C @ healthy.W))
    order = [int(i) for i in np.argsort(reach)[::-1][:k] if reach[i] > 0]
    total = float(sum(reach[i] for i in order)) or 1.0
    out = []
    for j in order:
        into = C[:, j] * damaged.damage          # which damaged areas this one can reach
        tops = [int(i) for i in np.argsort(into)[::-1][:2] if into[i] > 0]
        if not tops:   # no direct fibre into any damaged area: it can only help one step further on
            two = (C @ healthy.W)[:, j] * damaged.damage
            tops = [int(i) for i in np.argsort(two)[::-1][:2] if two[i] > 0]
            if not tops:   # fall back to the matching-area ("twin") link, which always exists
                tops = [int(np.argmax(damaged.damage))]
                route = "twin"
            else:
                route = "two-step"
        else:
            route = "direct" if direct[tops[0], j] > 0 else "two-step"
        out.append({"area": healthy.region_names[j], "share": round(float(reach[j]) / total, 3),
                    "route": route, "reaches": [damaged.region_names[i] for i in tops]})
    return out


def swat3_meta() -> dict:
    """What the v3 layer in the page needs: the categories, which category each disease is in, the
    four steps, and when this page was built (so a stale browser tab is obvious)."""
    from datetime import datetime
    return {"built": datetime.now().strftime("%d %b %H:%M"),
            "categories": categories(), "uncategorised": uncategorised(),
            "category_of": {name: key for name, key in CATEGORY.items()},
            "steps": [{"key": "identify", "label": "1 · Identify"},
                      {"key": "evaluate", "label": "2 · Evaluate"},
                      {"key": "predict", "label": "3 · Predict and simulate"},
                      {"key": "recommend", "label": "4 · Recommend"}]}


def with_swat3(payload: dict) -> dict:
    """Add the v3 meta to a CareService payload (used for the first page and for every reload)."""
    payload = dict(payload)
    payload["meta"] = {**payload["meta"], "swat3": swat3_meta()}
    return payload


def swat3_page(cfg: dict, payload: dict) -> str:
    """The whole app as one HTML page: the Brain SWAT viewer with the v3 layer on top."""
    import json

    from .viewer import _mesh_payload, area_info
    payload = with_swat3(payload)
    payload["meta"] = {**payload["meta"], "interactive": True}
    payload["specialization"] = {s: cfg[f"{s}_hemisphere"].get("specialization", s)
                                 for s in ("left", "right")}
    payload["mesh"] = {s: _mesh_payload(cfg, s) for s in ("left", "right")}
    payload["area_info"] = area_info(cfg)
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "__BRAIN_DATA__", json.dumps(payload, separators=(",", ":")))
