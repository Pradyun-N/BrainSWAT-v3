"""The REAL movement outcomes for category B: what rehabilitation actually buys, in points.

    python scripts/movement_scores.py

Our only real outcome so far was language (WAB-AQ, from ARC). These three open cohorts carry MOVEMENT
scores for stroke patients, which is what category B is really about (R3-TODO-2):

  rehandbci  19 patients, up to 30 rehabilitation sessions each, Fugl-Meyer upper extremity and ARAT
  fnirseeg   16 post-stroke patients over 84 sessions, Fugl-Meyer and ARAT
  hsstroke   14 chronic stroke patients, Fugl-Meyer before and after

It reads the score tables only (the recordings are 20+ GB and are not needed here), and writes
  results/reference/movement.md    what real patients scored, and how much they changed
  external/movement_scores.csv     the per-person rows (derived data: stays out of git)

The point of this table: when the model says a plan keeps or regains some of the job, these are the
numbers a clinician already knows, so the claim can be put next to them instead of standing alone.
Fugl-Meyer upper extremity runs 0-66; the smallest change a patient can feel is about 5 points
(the "minimal clinically important difference" quoted in stroke rehabilitation trials).
"""
import csv
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
EXT, OUT = ROOT / "external", ROOT / "results" / "reference"
CELL = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*)>(.*?)</c>', re.S)
VAL = re.compile(r"<v>(.*?)</v>", re.S)
INLINE = re.compile(r"<t[^>]*>(.*?)</t>", re.S)


def read_xlsx(path: Path) -> dict[str, list[list[str]]]:
    """Read a spreadsheet without extra libraries: a .xlsx file is a zip of XML."""
    with zipfile.ZipFile(path) as z:
        shared = (INLINE.findall(z.read("xl/sharedStrings.xml").decode("utf-8"))
                  if "xl/sharedStrings.xml" in z.namelist() else [])
        shared = [re.sub(r"<[^>]+>", "", s) for s in shared]
        sheets = {}
        for name in sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet")):
            rows: dict[int, dict[int, str]] = {}
            for col, row, attrs, body in CELL.findall(z.read(name).decode("utf-8")):
                v = VAL.search(body)
                text = ""
                if 't="inlineStr"' in attrs:
                    text = "".join(INLINE.findall(body))
                elif v is not None:
                    text = v.group(1)
                    if 't="s"' in attrs and text.isdigit() and int(text) < len(shared):
                        text = shared[int(text)]
                c = 0
                for ch in col:
                    c = c * 26 + (ord(ch) - 64)
                rows.setdefault(int(row), {})[c - 1] = re.sub(r"<[^>]+>", "", text).strip()
            if rows:
                width = max(max(r) for r in rows.values()) + 1
                sheets[Path(name).stem] = [[rows[i].get(j, "") for j in range(width)]
                                           for i in sorted(rows)]
    return sheets


def number(x: str):
    try:
        return float(str(x).replace(",", "."))
    except (TypeError, ValueError):
        return None


def find_columns(header: list[str], *words: str) -> list[int]:
    """Columns whose title mentions any of these words (Fugl-Meyer is spelled several ways)."""
    out = []
    for i, h in enumerate(header):
        low = h.lower()
        if any(w in low for w in words):
            out.append(i)
    return out


def from_rehandbci() -> tuple[list[dict], list[str]]:
    path = EXT / "rehandbci" / "Participants_Information.xlsx"
    if not path.exists():
        return [], []
    rows, notes = [], []
    for sheet, table in read_xlsx(path).items():
        if len(table) < 2:
            continue
        header = table[0]
        cols = find_columns(header, "fugl", "fma", "arat")
        ids = find_columns(header, "participant", "id", "subject")
        if not cols:
            notes.append(f"{sheet}: {', '.join(h for h in header if h)[:120]}")
            continue
        for r in table[1:]:
            if not any(r):
                continue
            rows.append({"cohort": "rehandbci", "person": r[ids[0]] if ids else "",
                         **{header[c] or f"col{c}": r[c] for c in cols if c < len(r)}})
    return rows, notes


def from_fnirseeg() -> list[dict]:
    path = EXT / "fnirseeg" / "Patients scales.xlsx"
    if not path.exists():
        return []
    rows = []
    for table in read_xlsx(path).values():
        if len(table) < 2:
            continue
        header = table[0]
        for r in table[1:]:
            if any(r):
                rows.append({"cohort": "fnirseeg",
                             **{(header[i] or f"col{i}"): v for i, v in enumerate(r)}})
    return rows


def from_hsstroke() -> list[dict]:
    path = EXT / "hsstroke" / "participants.tsv"
    if not path.exists():
        return []
    return [{"cohort": "hsstroke", **r} for r in csv.DictReader(path.open(newline=""), delimiter="\t")]


def change_summary(rows: list[dict], before_words, after_words) -> dict | None:
    """Average before, after and change, for whichever columns look like a before/after pair."""
    if not rows:
        return None
    keys = list(rows[0])
    b = [k for k in keys if any(w in k.lower() for w in before_words)]
    a = [k for k in keys if any(w in k.lower() for w in after_words)]
    if not (b and a):
        return None
    pairs = [(number(r.get(b[0])), number(r.get(a[0]))) for r in rows]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    before = sum(x for x, _ in pairs) / len(pairs)
    after = sum(y for _, y in pairs) / len(pairs)
    gained = [y - x for x, y in pairs]
    return {"people": len(pairs), "before": before, "after": after,
            "change": after - before, "best": max(gained), "worst": min(gained),
            "felt_it": sum(g >= 5 for g in gained), "columns": (b[0], a[0])}


def main() -> int:
    reh, notes = from_rehandbci()
    fni, hss = from_fnirseeg(), from_hsstroke()
    rows = reh + fni + hss
    if not rows:
        print("no score tables yet: run python scripts/fetch_reference.py --scores-only")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with (EXT / "movement_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    L = ["# What rehabilitation really buys, in points (category B)", "",
         "Real movement scores for stroke patients, from three open cohorts. The model's claims about",
         "function kept belong next to these numbers, not on their own. Fugl-Meyer upper extremity runs",
         "0-66, and about 5 points is the smallest change a patient can feel.", "",
         "| Cohort | People | Score | Before | After | Change | Felt it (5+ points) |",
         "|---|---|---|---|---|---|---|"]
    any_pair = False
    for name, group, before, after in (
            ("hsstroke", hss, ("fma_pre", "pre"), ("fma_post", "post")),
            ("rehandbci", reh, ("pre", "baseline", "before", "t0"), ("post", "after", "final", "t1")),
            ("fnirseeg", fni, ("pre", "baseline", "before"), ("post", "after", "final"))):
        s = change_summary(group, before, after)
        if s:
            any_pair = True
            L.append(f"| {name} | {s['people']} | {s['columns'][0]} &rarr; {s['columns'][1]} | "
                     f"{s['before']:.1f} | {s['after']:.1f} | {s['change']:+.1f} "
                     f"(best {s['best']:+.0f}, worst {s['worst']:+.0f}) | {s['felt_it']} of {s['people']} |")
        elif group:
            L.append(f"| {name} | {len(group)} | in the table, no before/after pair found | | | | |")
    if not any_pair:
        L.append("| | | no before/after pair found yet | | | | |")
    L += ["", f"Rows: {len(rows)} people in all "
              f"(rehandbci {len(reh)}, fnirseeg {len(fni)}, hsstroke {len(hss)}).",
          f"The per-person rows are in `external/movement_scores.csv` (derived data, never committed).", ""]
    if notes:
        L += ["Columns seen but not recognised as scores, for the next pass:", ""] + \
             [f"* {n}" for n in notes] + [""]
    L += ["These are real people's measured scores. Nothing here is a prediction, and nothing here was",
          "healed by us: it is what rehabilitation achieved, so our numbers can be judged against it.", ""]
    (OUT / "movement.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
