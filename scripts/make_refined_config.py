"""Turn results/gpu_fit/best.json into configs/hcp_refined.yaml (configs/hcp.yaml is left as it was)."""
import json
import os
from pathlib import Path

import yaml

os.chdir(Path(__file__).resolve().parents[1])


def main() -> None:
    b = json.loads(Path("results/gpu_fit/best.json").read_text())
    p = b["params"]
    cfg = yaml.safe_load(Path("configs/hcp.yaml").read_text(encoding="utf-8"))
    for side, s in (("left", "l"), ("right", "r")):
        cfg[f"{side}_hemisphere"]["dynamics"] = {k: round(p[f"{k}_{s}"], 4) for k in ("leak", "gain", "noise")}
    cfg["corpus_callosum"].update(strength=round(p["strength"], 4), wiring="both" if p["mirror"] > 0 else "real",
                                  mirror_weight=round(p["mirror"], 4))
    head = ("# REFINED settings, written by scripts/make_refined_config.py from results/gpu_fit (see summary.md there).\n"
            f"# Fitted to resting left-right correlation in healthy people (ABIDE controls). Model: {b['variant']}.\n"
            f"# Match on scanning sites it never saw: {b['scores'][b['variant']]['heldout']:.3f}. Everything else is as in configs/hcp.yaml.\n")
    Path("configs/hcp_refined.yaml").write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("wrote configs/hcp_refined.yaml")


if __name__ == "__main__":
    main()
