import csv
import importlib.util
import json

from common import HERE, gt, inditex_labels, price

ROUND3 = {


    "N1_low2": ("N1-low", "N1 with low thinking (run 2, the lower of two identical runs; shown)"),
    "N1_low": ("N1-low run 1", "N1-low, run 1 (the higher of the two)"),
    "N1_high": ("N1-high", "N1 with high thinking"),
    "N1_lite": ("N1-lite", "N1 on Gemini 3.5 Flash-Lite"),
    "N1_h4low": ("N1-G4", "N1 on Gemini 4 Hydrogen, low thinking"),
}
EXTRA = {

    "N1-low+VP4-low": "N1-low (run 2) + VP4-low answers merged (VP4 with low thinking; shown)",
    "N1-low run 1+VP4-low": "N1-low run 1 + VP4-low answers merged",
}
UNIQUE_VIDEOS = 86036


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tagger_own_price(path):
    out = {}
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("status") == "ok":
                out[r["clip_id"]] = (r.get("families") or [], price(r["model"], r, "intro"),
                                     price(r["model"], {**r, "cached_tokens": 0}, "intro"), float(r["seconds"]))
    return out


def patch(m12):
    base = m12.sources

    def sources(split):
        src = base(split)
        if split == "test":
            for tag, (name, _) in ROUND3.items():
                a = tagger_own_price(HERE / "results" / f"test_{tag}" / "V.jsonl")
                if a:
                    src[name] = a
            a = tagger_own_price(HERE / "results" / "test_VP4_low" / "VP4.jsonl")
            if a:
                src["VP4-low"] = a
        return src
    m12.sources = sources
    for tag, (name, desc) in ROUND3.items():
        m12.DESC[name] = (desc, m12.ORANGE, "o", 1, True)
    for name, desc in EXTRA.items():
        m12.DESC[name] = (desc, m12.ORANGE, "s", 2, True)
    return m12


def table3():
    m12 = patch(module("12_chart_all.py", "chartall_r3"))
    rows, clips, fashion, missing = m12.build("test")
    assert len(clips) == 136, f"test clips changed: {len(clips)}"
    for r in rows:
        if r["candidate"] == "N1-low run 1+VP4-low":
            r["candidate"] = "N1-low+VP4-low run 1"
    return rows, clips


def pipeline(names=("N1", "N1-low")):
    u = module("13_unified.py", "unified_r3")
    patch(u.m12)
    u.STAGE2, u.SYSTEM_S2, u.SYSTEM_S1 = list(u.STAGE2), list(names), ["R7", "R1", "perfect"]
    truth, clips, fams, usd = u.stage2("test")
    rows = u.systems(truth, clips, fams, usd)
    for r in rows:
        r["usd_unique_list"] = round(r["usd_per_1000_videos"] * UNIQUE_VIDEOS / 1000)
    return rows, clips


def by_type(names=("N1", "N1-low")):
    m12 = patch(module("12_chart_all.py", "chartall_r3t"))
    rows, clips, _, _ = m12.build("test")
    src, truth, ind = m12.sources("test"), gt(), inditex_labels()
    s4 = m12.s4
    out = []
    for n in names:
        per = {}
        for c in clips:
            per.setdefault(ind[c], []).append(s4.set_f1(truth[c], src[n][c][0]))
        for t, v in sorted(per.items(), key=lambda kv: -len(kv[1])):
            out.append((n, t, len(v), round(sum(v) / len(v), 3)))
    return out


def write(rows, path, cols):
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in cols) + " |" for r in rows]
    return "\n".join(lines)


def main():
    out = HERE / "out" / "test"
    rows, clips = table3()
    rows.sort(key=lambda r: -r["f1"])
    cols = ["candidate", "clips", "f1", "lo", "hi", "diff_vs_V", "diff_lo", "diff_hi", "precision", "recall",
            "recall_footwear", "grouped_f1", "families_per_video", "usd_per_hour_nocache", "usd_per_hour_billed"]
    md = ["# Table 3 with round 3 (test, %d clips, paired vs V as in Table 3)" % len(clips), "",
          "Round-3 rows: " + "; ".join(f"{n} = {d}" for n, d in ROUND3.values()) + ".", "",
          "Extra test run outside the round-4 rule (PROTOCOL.md, 'Round 4 addendum'): "
          + "; ".join(f"{n} = {d}" for n, d in EXTRA.items()).replace("N1-low run 1+VP4-low", "N1-low+VP4-low run 1")
          + ".", "",
          write(rows, out / "round3_table3", cols)]
    (out / "round3_table3.md").write_text("\n".join(md) + "\n")
    prow, pclips = pipeline()
    pcols = ["stage1", "stage2", "f1", "lo", "hi", "clips", "fashion_passed", "notfashion_passed",
             "usd_per_1000_videos", "usd_stage1", "usd_unique_list"]
    md = ["# Whole pipeline with N1-low (test, offline from saved answers, as 13_unified.py)", "",
          f"Garment F1 on {len(pclips)} fashion clips (a blocked clip gets no garments); cost per 1,000 videos of the "
          f"300-clip test mix, billed, introductory price; usd_unique_list = x {UNIQUE_VIDEOS:,} unique videos.", "",
          write(prow, out / "round3_pipeline", pcols)]
    (out / "round3_pipeline.md").write_text("\n".join(md) + "\n")
    bt = by_type()
    md = ["# F1 by video type (test, Inditex labels)", "", "| method | type | clips | F1 |", "|---|---|---|---|"]
    md += [f"| {n} | {t} | {k} | {f} |" for n, t, k, f in bt]
    (out / "round3_by_type.md").write_text("\n".join(md) + "\n")
    print((out / "round3_table3.md").read_text())
    print((out / "round3_pipeline.md").read_text())
    print((out / "round3_by_type.md").read_text())


if __name__ == "__main__":
    main()
