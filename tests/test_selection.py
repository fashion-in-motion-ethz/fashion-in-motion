"""Selection logic on toy records - no video or model needed.  Run: python -m pytest tests -q"""
import yaml
from pathlib import Path

from pipeline.selection import STRATEGIES, coverage, unit_values

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config.yaml"))["select"]


def rec(i, view="front", upper=0.0, arms=0.0, lower=0.0, legs=0.0, feet=0.0, size=0.5, sharp=200):
    return {"i": i, "t": float(i), "view": view, "size": size, "crop_sharpness": sharp,
            "occlusion": 0.0, "frame_usable": True, "truncated": [], "det": 0,
            "regions": dict(upper=upper, arms=arms, lower=lower, legs=legs, feet=feet),
            "full_body": min(upper, lower, legs)}


def _run(name, recs, budget=4):
    rb = {r["i"]: r for r in recs}
    frames = [{"i": r["i"], "t": r["t"]} for r in recs]
    return STRATEGIES[name](frames, rb, {}, budget, CFG)


def test_never_fully_visible_combines_torso_and_legs():
    # nobody is ever fully visible: 5 torso-only close-ups, 1 legs-only shot
    recs = [rec(i, upper=0.95, arms=0.9) for i in range(5)] + [rec(5, lower=0.9, legs=0.9, feet=0.9)]
    picks = _run("coverage", recs)
    assert {p["i"] for p in picks} >= {5}, "the only legs frame must be picked"
    assert len(picks) == 2, "redundant torso frames add nothing"
    assert _run("gate", recs) == [], "a full-body gate rejects every frame here"


def test_back_view_seen_once_is_kept():
    recs = [rec(i, upper=0.9, lower=0.9, legs=0.9, feet=0.9) for i in range(6)]
    recs.append(rec(6, view="back", upper=0.9, lower=0.9, legs=0.9))
    picks = {p["i"] for p in _run("coverage", recs)}
    assert 6 in picks


def test_coverage_metric_bounds():
    recs = [rec(0, upper=1, lower=1, legs=1, feet=1, arms=1)]
    vals = [unit_values(r, CFG) for r in recs]
    assert coverage(vals, vals, CFG["unit_weights"])["ratio"] == 1.0
    assert coverage([], vals, CFG["unit_weights"])["ratio"] == 0.0
