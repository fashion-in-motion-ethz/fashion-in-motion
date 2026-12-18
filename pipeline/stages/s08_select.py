"""Stage 8 - choose keyframes per (scene, protagonist).

The strategy logic lives in pipeline/selection.py. This stage loads files, runs the chosen
strategy, and also scores every strategy in `select.compare` at the same budget so you can
compare them in the report.

In:  frames.json, scenes.json, protagonists.json, visibility.json  (+ quality.json, optional)
Out: keyframes.json
"""
from collections import defaultdict

from ..common import frames_by_scene
from ..selection import STRATEGIES, coverage, unit_values

NAME = "select"
REQUIRES = ["frames.json", "scenes.json", "protagonists.json", "visibility.json"]
OPTIONAL = ["quality.json"]
PRODUCES = ["keyframes.json"]


def run(run, cfg):
    c = cfg["select"]
    frames = run.read("frames.json")["frames"]
    scenes = run.read("scenes.json")["scenes"]
    prot = run.read("protagonists.json")["scenes"]
    recs = run.read("visibility.json")["records"]
    fq = run.read("quality.json")["frames"] if run.exists("quality.json") else {}
    by_scene = frames_by_scene(frames, scenes)

    recs_by = defaultdict(dict)  # (scene, track) -> {i: record}
    for r in recs:
        recs_by[(r["scene"], r["track"])][r["i"]] = r

    items, skipped = [], []
    comparison = {s: {"frames": 0, "ratios": []} for s in c["compare"]}
    for sc in prot:
        if not sc["protagonists"]:
            skipped.append({"scene": sc["scene"], "status": sc["status"]})
            continue
        for p in sc["protagonists"]:
            rb = recs_by[(sc["scene"], p["track"])]
            all_vals = [unit_values(r, c) for r in rb.values()]

            def score(picks):
                vals = [unit_values(rb[x["i"]], c) for x in picks if x["i"] in rb]
                return coverage(vals, all_vals, c["unit_weights"])

            picks = STRATEGIES[c["strategy"]](by_scene[sc["scene"]], rb, fq, c["budget"], c)
            for x in picks:
                x["t"] = next(fr["t"] for fr in frames if fr["i"] == x["i"])
                x["det"] = rb[x["i"]]["det"] if x["i"] in rb else None
            cov = score(picks)
            alt = {}
            for s in c["compare"]:
                sp = picks if s == c["strategy"] else STRATEGIES[s](by_scene[sc["scene"]], rb, fq, c["budget"], c)
                r = score(sp)["ratio"]
                alt[s] = {"frames": [x["i"] for x in sp], "coverage": r}
                comparison[s]["frames"] += len(sp)
                if r is not None:
                    comparison[s]["ratios"].append(r)
            items.append({"scene": sc["scene"], "track": p["track"], "scene_status": sc["status"],
                          "n_candidates": len(rb), "n_scene_frames": len(by_scene[sc["scene"]]),
                          "picks": picks, "coverage": cov, "compare": alt})

    comp = {s: {"frames": v["frames"],
                "mean_coverage": round(sum(v["ratios"]) / len(v["ratios"]), 3) if v["ratios"] else None,
                "n": len(v["ratios"])} for s, v in comparison.items()}
    run.write("keyframes.json", {"strategy": c["strategy"], "budget": c["budget"],
                                 "items": items, "skipped_scenes": skipped, "comparison": comp})
    return {"keyframes": sum(len(x["picks"]) for x in items), "groups": len(items)}
