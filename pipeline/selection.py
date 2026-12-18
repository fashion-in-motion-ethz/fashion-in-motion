"""Keyframe selection strategies and the coverage metric.

Everything here is pure functions over plain dicts (no I/O, no models), so it is easy to
unit-test, plot, and swap. Stage 8 (stages/s08_select.py) only loads files and calls these.

Vocabulary
----------
record     one protagonist in one frame (a row of visibility.json)
unit       one thing the tagger needs to see: e.g. "upper_front" = the top garment from the front
value      how well a record shows a unit, 0..1 (region visibility x view x quality)
coverage   for a set of frames: sum over units of the best value any picked frame has,
           divided by the best value available in the whole scene. 1.0 = nothing visible
           in the scene was left out.
"""
from __future__ import annotations

UNITS = ["upper_front", "upper_back", "arms", "lower_front", "lower_back", "legs", "feet"]

VIEW_WEIGHTS = {  # (front, back)
    "front": (1.0, 0.0), "back": (0.0, 1.0), "side": (0.5, 0.5), "unknown": (0.5, 0.5),
}


# ------------------------------------------------------------------ value of a record

def quality_factor(rec: dict, c: dict) -> float:
    """How usable this view of the person is, independent of which regions are visible."""
    if not rec.get("frame_usable", True):
        return 0.0
    size = min(1.0, rec["size"] / c["good_height"])
    sharp = min(1.0, rec["crop_sharpness"] / c["sharp_target"])
    # a side cut by the frame edge hides part of the garment (top/bottom already handled per region)
    cut = 0.7 ** sum(1 for s in rec.get("truncated", []) if s in ("left", "right"))
    return size * (0.5 + 0.5 * sharp) * (1.0 - rec["occlusion"]) * cut


def unit_values(rec: dict, c: dict) -> dict[str, float]:
    q = quality_factor(rec, c)
    r = rec["regions"]
    wf, wb = VIEW_WEIGHTS.get(rec["view"], (0.5, 0.5))
    return {
        "upper_front": r["upper"] * wf * q,
        "upper_back": r["upper"] * wb * q,
        "arms": r["arms"] * q,
        "lower_front": r["lower"] * wf * q,
        "lower_back": r["lower"] * wb * q,
        "legs": r["legs"] * q,
        "feet": r["feet"] * q,
    }


# ------------------------------------------------------------------ coverage metric

def best_per_unit(values: list[dict]) -> dict[str, float]:
    return {u: max([v[u] for v in values] or [0.0]) for u in UNITS}


def coverage(picked_vals: list[dict], all_vals: list[dict], weights: dict) -> dict:
    avail = best_per_unit(all_vals)
    got = best_per_unit(picked_vals)
    tot_a = sum(weights[u] * avail[u] for u in UNITS)
    tot_g = sum(weights[u] * got[u] for u in UNITS)
    return {"ratio": round(tot_g / tot_a, 3) if tot_a > 0 else None,
            "available": {u: round(avail[u], 3) for u in UNITS},
            "achieved": {u: round(got[u], 3) for u in UNITS}}


# ------------------------------------------------------------------ strategies
# Each strategy: (scene_frames, recs_by_i, frame_quality, budget, c) -> [pick, ...]
#   scene_frames : all analysis frames of the scene, in time order ([{i, t, ...}])
#   recs_by_i    : {i: record} for this protagonist (frames where they were detected)
#   frame_quality: {str(i): {...}} from quality.json, may be empty
#   pick         : {"i": int, "why": str}

def _spread(items, k, key_t):
    """Greedy top-k by score with a minimum time gap. items: [(score, i, t)]."""
    out = []
    for s, i, t in sorted(items, reverse=True):
        if len(out) >= k:
            break
        if all(abs(t - key_t[j]) >= key_t["_gap"] for j in out):
            out.append(i)
    return out


def strat_uniform(scene_frames, recs_by_i, frame_quality, budget, c):
    """Baseline: evenly spaced frames, blind to content."""
    n = len(scene_frames)
    if n == 0:
        return []
    k = min(budget, n)
    idx = sorted({int((m + 0.5) * n / k) for m in range(k)})
    return [{"i": scene_frames[x]["i"], "why": "evenly spaced"} for x in idx]


def strat_sharpness(scene_frames, recs_by_i, frame_quality, budget, c):
    """The original approach: sharpest whole frames (Laplacian variance)."""
    key_t = {fr["i"]: fr["t"] for fr in scene_frames} | {"_gap": c["min_gap_s"]}
    items = [(frame_quality.get(str(fr["i"]), {}).get("sharpness", 0.0), fr["i"], fr["t"])
             for fr in scene_frames]
    return [{"i": i, "why": "sharpest frame"} for i in _spread(items, budget, key_t)]


def strat_gate(scene_frames, recs_by_i, frame_quality, budget, c):
    """Visibility gate: best full-body views of the protagonist (no notion of complementarity)."""
    key_t = {fr["i"]: fr["t"] for fr in scene_frames} | {"_gap": c["min_gap_s"]}
    items = [(r["full_body"] * quality_factor(r, c), i, r["t"]) for i, r in recs_by_i.items()]
    items = [x for x in items if x[0] > 0]
    return [{"i": i, "why": "best full-body view"} for i in _spread(items, budget, key_t)]


def strat_coverage(scene_frames, recs_by_i, frame_quality, budget, c):
    """Greedy set cover: keep adding the frame that shows the most not-yet-seen garment evidence.

    Works when nobody is ever fully visible (it combines a torso frame and a legs frame)
    and naturally skips redundant frames (they add no gain), so it often uses < budget.
    """
    w = c["unit_weights"]
    vals = {i: unit_values(r, c) for i, r in recs_by_i.items()}
    best = {u: 0.0 for u in UNITS}
    picks = []
    while len(picks) < budget:
        cand = []
        for i, v in vals.items():
            if any(p["i"] == i for p in picks):
                continue
            gains = {u: w[u] * max(0.0, v[u] - best[u]) for u in UNITS}
            cand.append((sum(gains.values()), i, gains))
        if not cand:
            break
        g, i, gains = max(cand, key=lambda x: x[0])
        if g < c["min_gain"]:
            break
        new = [u for u in UNITS if gains[u] > 0.02]
        picks.append({"i": i, "why": "adds " + ", ".join(new), "gain": round(g, 3)})
        for u in UNITS:
            best[u] = max(best[u], vals[i][u])
    return picks


STRATEGIES = {
    "uniform": strat_uniform,
    "sharpness": strat_sharpness,
    "gate": strat_gate,
    "coverage": strat_coverage,
}
