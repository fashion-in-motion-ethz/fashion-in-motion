import importlib.util

from common import HERE, gt

MARGIN = -0.03


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r3 = module("19_round3.py", "round3_r4")
ca = module("12_chart_all.py", "chartall_r4")
s4 = ca.s4


def sources(split, low="N1_low"):
    src = ca.sources(split)
    for name, folder, file in (("N1-low", low, "V"), ("VP4-low", "VP4_low", "VP4")):
        a = r3.tagger_own_price(HERE / "results" / f"{split}_{folder}" / f"{file}.jsonl")
        if a:
            src[name] = a
    return src


def evaluate(split, low="N1_low"):
    truth = gt()
    if split == "dev":
        _, clips, _, _ = ca.build("dev")
    else:
        _, clips = r3.table3()
    src = sources(split, low)
    need = ["N1", "VP4", "N1-low", "VP4-low"] if split == "test" or "VP4-low" in src else ["N1", "VP4", "N1-low"]
    if not all(n in src for n in need):
        return None
    missing = {n: [c for c in clips if c not in src[n]] for n in need}
    clips = [c for c in clips if all(c in src[n] for n in need)]
    methods = {"N1": ["N1"], "N1-low": ["N1-low"], "N1+VP4": ["N1", "VP4"]}
    if "VP4-low" in need:
        methods["N1-low+VP4-low"] = ["N1-low", "VP4-low"]
    secs = sum(src["V"][c][3] for c in clips)
    rows, f1 = {}, {}
    for m, parts in methods.items():
        pred = {c: set().union(*[set(src[p][c][0]) for p in parts]) for c in clips}
        f1[m] = {c: s4.set_f1(truth[c], pred[c]) for c in clips}
        lo, hi = s4.bootstrap(f1[m], clips)
        tp = sum(len(set(truth[c]) & pred[c]) for c in clips)
        rows[m] = {"f1": sum(f1[m].values()) / len(clips), "lo": lo, "hi": hi,
                   "P": tp / max(sum(len(pred[c]) for c in clips), 1), "R": tp / sum(len(truth[c]) for c in clips),
                   "nocache": sum(src[p][c][2] for p in parts for c in clips) / secs * 3600,
                   "billed": sum(src[p][c][1] for p in parts for c in clips) / secs * 3600}
    comps = [("N1-low", "N1", "reported")]
    if "N1-low+VP4-low" in methods:
        comps.append(("N1-low+VP4-low", "N1+VP4", "rule"))
        comps.append(("N1-low+VP4-low", "N1-low", "reported"))
    out = []
    for a, b, kind in comps:
        d, dlo, dhi = s4.paired(f1[a], f1[b], clips)
        verdict = ("reported" if kind == "reported" else "no loss (range above -0.03)" if dlo > MARGIN else
                   "loss (range below 0)" if dhi < 0 else "unclear (range reaches below -0.03)")
        out.append((a, b, d, dlo, dhi, verdict))
    return clips, rows, out, missing


def main():
    md = ["# Round 4 (rules: PROTOCOL.md, 'Round 4', written before any round-4 call)", ""]
    for split, low, title in (("dev", "N1_low", "dev"),
                              ("test", "N1_low", "test, N1-low run 1 (extra run outside the round-4 rule)"),
                              ("test", "N1_low2", "test, N1-low run 2 (extra run outside the round-4 rule)")):
        res = evaluate(split, low)
        if res is None:
            md.append(f"## {title}: not run (yet)")
            md.append("")
            continue
        clips, rows, comps, missing = res
        md += [f"## {title}: {len(clips)} clips", "",
               "| method | F1 [95%] | P | R | $/h no cache | $/h billed |", "|---|---|---|---|---|---|"]
        md += [f"| {m} | {r['f1']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {r['P']:.2f} | {r['R']:.2f} | "
               f"{r['nocache']:.2f} | {r['billed']:.2f} |" for m, r in rows.items()]
        md += ["", "| comparison | paired difference [95%] | verdict |", "|---|---|---|"]
        md += [f"| {a} vs {b} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {v} |" for a, b, d, lo, hi, v in comps]
        miss = {n: len(v) for n, v in missing.items() if v}
        md += ["", f"Clips without an answer (dropped): {miss or 'none'}", ""]
    (HERE / "out" / "round4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
