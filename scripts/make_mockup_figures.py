"""Render the real HCP hemispheres as transparent PNGs for the interface mock-up.

Uses the project's own brain file (data/processed/hcp_brain.npz): the real Glasser surfaces,
32,492 vertices and 180 named areas per side. Highlighted areas are passed per view, so the
pictures show the same areas the model works with, not a drawing of a brain.

    python scripts/make_mockup_figures.py            # -> results/mockup/*.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mockup"

BASE = (0.105, 0.139, 0.196)       # slate cortex
EDGE = (0.172, 0.227, 0.313)
HILITE = {
    "affected": (0.761, 0.337, 0.184),   # #C2562F
    "risk": (0.910, 0.639, 0.239),       # #E8A33D
    "twin": (0.184, 0.482, 0.306),       # #2F5F3E
    "watch": (0.310, 0.659, 0.878),      # #4FA8E0
}

# view name -> (side, elevation, azimuth, {area: role})
VIEWS = {
    "groupA-left": ("left", 6, 0, {"EC": "affected", "PeEc": "affected", "H": "risk",
                                   "PreS": "risk", "RSC": "watch", "POS1": "watch"}),
    "groupA-right": ("right", 6, 180, {"EC": "twin", "PeEc": "twin", "H": "twin",
                                       "PreS": "twin", "RSC": "watch", "POS1": "watch"}),
    "groupB-left": ("left", 24, 180, {"4": "affected", "3b": "affected", "1": "risk",
                                      "6d": "risk", "6a": "watch"}),
    "groupB-right": ("right", 24, 0, {"4": "twin", "3b": "twin", "1": "twin",
                                      "6d": "twin", "6a": "watch"}),
}


def shade(colors: np.ndarray, normals: np.ndarray, light=(-0.4, 0.3, 0.86)) -> np.ndarray:
    """Simple lambert shading so the folds are visible."""
    light = np.asarray(light, float)
    light = light / np.linalg.norm(light)
    n = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9)
    lit = np.clip(np.abs(n @ light), 0.0, 1.0)
    factor = (0.45 + 0.55 * lit)[:, None]
    return np.clip(colors * factor, 0, 1)


def render(data, name: str, side: str, elev: float, azim: float, highlight: dict) -> Path:
    verts = np.asarray(data[f"{side}_verts"], float)
    faces = np.asarray(data[f"{side}_faces"], int)
    vregion = np.asarray(data[f"{side}_vertex_region"], int)
    names = [str(s) for s in data["names"]]
    local = [n.split("_", 1)[1] if "_" in n else n for n in names[:180]]

    # role per area index (0-based), from the names in this view
    roles = {}
    for area, role in highlight.items():
        if area in local:
            roles[local.index(area)] = role
        else:
            print(f"  ! {name}: no area called {area}", file=sys.stderr)

    tri = verts[faces]
    face_region = vregion[faces[:, 0]] - 1          # region ids are 1..180
    colors = np.tile(np.array(BASE), (len(faces), 1))
    for idx, role in roles.items():
        colors[face_region == idx] = HILITE[role]

    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    colors = shade(colors, normals)

    fig = plt.figure(figsize=(3.6, 3.0), dpi=200)
    ax = fig.add_subplot(111, projection="3d")
    coll = Poly3DCollection(tri, facecolors=colors, linewidths=0, antialiased=False)
    coll.set_edgecolor(EDGE)
    ax.add_collection3d(coll)

    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span = (hi - lo).max() / 2 * 0.64
    mid = (hi + lo) / 2
    for setter, m in ((ax.set_xlim, mid[0]), (ax.set_ylim, mid[1]), (ax.set_zlim, mid[2])):
        setter(m - span, m + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, transparent=True, dpi=200)
    plt.close(fig)
    print(f"  {path.name}  {path.stat().st_size // 1024} KB")
    return path


def main() -> None:
    data = np.load(ROOT / "data" / "processed" / "hcp_brain.npz", allow_pickle=True)
    print(f"rendering {len(VIEWS)} views from the real Glasser surfaces")
    for name, (side, elev, azim, highlight) in VIEWS.items():
        render(data, name, side, elev, azim, highlight)


if __name__ == "__main__":
    main()
