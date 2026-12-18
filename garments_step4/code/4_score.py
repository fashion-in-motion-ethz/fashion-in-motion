import argparse
import ast
import csv
import json
import random
import re
from pathlib import Path

from common import CONFIG, HERE, eval_clips, gt, gt_labels, inditex_labels, load_draft, p, price

BENCH_NEW = HERE / "ref" / "bench" / "experiments" / "2026-12-04_dev_fulllength"
BENCH_OLD = p("../labels_github/bench/experiments/2026-11-23_dev_baseline")
IH_DIR = p("../garments_dev_2026-12-01/results/tagging")
FOOTWEAR = {"SHOES", "SNEAKERS", "HEELS", "FLATS & LOAFERS", "SANDALS", "BOOTS & ANKLE BOOTS"}
ACCESSORIES = {"BAGS", "JEWELRY", "GLASSES", "BELTS", "HEAD ACCESSORIES", "SCARVES & WRAPS", "OTHER ACCESSORIES",
               "HATS", "GLOVES", "WALLETS", "WATCHES", "SOCKS"}


def kind(fam):
    return "footwear" if fam in FOOTWEAR else "accessories" if fam in ACCESSORIES else "clothing"


def set_f1(gold, pred):
    gold, pred = set(gold), set(pred)
    if not gold and not pred:
        return 1.0
    return 2 * len(gold & pred) / (len(gold) + len(pred))


def new_candidates(split, seconds):
    out, failures = {}, {}
    for name in CONFIG["inputs"]:
        path = HERE / "results" / split / f"{name}.jsonl"
        if not path.exists():
            continue
        recs, bad = {}, {}
        for r in map(json.loads, path.read_text().splitlines()):
            if r["status"] in ("ok", "no_frames"):
                recs[r["clip_id"]] = r
            else:
                bad[r["clip_id"]] = r["status"]
        out[name] = {c: {"families": r.get("families") or [], "seconds": r.get("seconds") or seconds.get(c),
                         "cost_intro": price(CONFIG["model"], r, "intro") if r["status"] == "ok" else 0.0,
                         "cost_list": price(CONFIG["model"], r, "list") if r["status"] == "ok" else 0.0,
                         "cost_nocache": price(CONFIG["model"], {**r, "cached_tokens": 0}, "intro")
                         if r["status"] == "ok" else 0.0,
                         "api_s": r.get("latency_s", 0.0) or 0.0, "status": r["status"],
                         "n_images": r.get("n_images", 0), "input_tokens": r.get("input_tokens", 0) or 0,
                         "cached_tokens": r.get("cached_tokens", 0) or 0,
                         "by_modality": r.get("input_by_modality") or {},
                         "output_tokens": r.get("output_tokens", 0) or 0,
                         "thinking_tokens": r.get("thinking_tokens", 0) or 0}
                     for c, r in recs.items()}
        failures[name] = len([c for c in bad if c not in recs])
    return out, failures


def bench_usage_cost(u, tier):
    if u.get("model") == "gemini-decision-1":
        return u["input_tokens"] * CONFIG["prices"]["gemini-decision-1"][tier][0] / 1e6
    pin, pcached, pout = CONFIG["prices"]["gemini-3.8-flash"][tier]
    cached = u.get("cached_content_token_count") or 0
    return ((u["input_tokens"] - cached) * pin + cached * pcached + u["output_tokens"] * pout) / 1e6


def as_list(v):
    return ast.literal_eval(v) if isinstance(v, str) else (v or [])


def bench_candidate(path, ungated_keys=None):
    if not path.exists():
        return None
    out = {}
    for r in map(json.loads, path.read_text().splitlines()):
        if r.get("run", 0) != 0 or r.get("error"):
            continue
        u = r["usage"] if isinstance(r["usage"], dict) else ast.literal_eval(r["usage"])
        fams = as_list(r["garments"])
        if ungated_keys is not None:
            ans = (r.get("raw") or {}).get("answers", {})
            fams = sorted(f for k, f in ungated_keys.items() if (ans.get(k) or {}).get("noul", 0) >= 0.5)
        out[r["clip_id"]] = {"families": fams, "seconds": float(r["duration_s"]),
                             "cost_intro": bench_usage_cost(u, "intro"), "cost_list": bench_usage_cost(u, "list"),
                             "cost_nocache": bench_usage_cost({**u, "cached_content_token_count": 0}, "intro"),
                             "api_s": float(r["latency_s"]), "status": "ok", "video_type": r.get("video_type")}
    return out


def ih_candidate(families_ok, seconds):
    plan = IH_DIR / "plan.json"
    if not plan.exists():
        return None
    clips = json.loads(plan.read_text())["clips"]
    out = {}
    for cid, v in clips.items():
        shas = v.get("keyframes") or []
        recs = [IH_DIR / "images" / f"{s}.json" for s in shas]
        if not shas or not all(q.exists() for q in recs):
            continue
        fams, ci, cl, cn, secs = set(), 0.0, 0.0, 0.0, 0.0
        for q in recs:
            d = json.loads(q.read_text())
            items = (d.get("parsed") or {}).get("list_of_items") or []
            fams |= {i.get("family") for i in items if i.get("family") in families_ok}
            u = d.get("usage") or {}
            usage = {"input_tokens": u.get("prompt_token_count", 0), "cached_tokens": u.get("cached_content_token_count", 0),
                     "output_tokens": u.get("candidates_token_count", 0) or 0, "thinking_tokens": u.get("thoughts_token_count", 0) or 0}
            ci += price("gemini-3.8-flash", usage, "intro")
            cl += price("gemini-3.8-flash", usage, "list")
            cn += price("gemini-3.8-flash", {**usage, "cached_tokens": 0}, "intro")
            secs += d.get("request_seconds") or 0
        out[cid] = {"families": sorted(fams), "seconds": seconds.get(cid), "cost_intro": ci, "cost_list": cl,
                    "cost_nocache": cn,
                    "api_s": secs, "status": "ok", "n_images": len(shas)}
    return out


def bootstrap(values_by_clip, clips, n=2000, seed=0):
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        s = [rng.choice(clips) for _ in clips]
        means.append(sum(values_by_clip[c] for c in s) / len(s))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired(f1_a, f1_b, clips, n=2000, seed=1):
    rng = random.Random(seed)
    diffs = {c: f1_a[c] - f1_b[c] for c in clips}
    means = sorted(sum(diffs[rng.choice(clips)] for _ in clips) / len(clips) for _ in range(n))
    return sum(diffs.values()) / len(clips), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def score(name, preds, truth, clips, draft, failures=0):
    have = [c for c in clips if c in preds]
    if not have:
        return None, {}
    f1 = {c: set_f1(truth[c], preds[c]["families"]) for c in have}
    gf1 = {c: set_f1(draft.grouped(truth[c]), draft.grouped(preds[c]["families"])) for c in have}
    tp = sum(len(set(truth[c]) & set(preds[c]["families"])) for c in have)
    npred = sum(len(preds[c]["families"]) for c in have)
    ntrue = sum(len(truth[c]) for c in have)
    by_kind = {}
    for k in ("clothing", "footwear", "accessories"):
        t = [(c, f) for c in have for f in truth[c] if kind(f) == k]
        by_kind[k] = (sum(f in preds[c]["families"] for c, f in t), len(t))
    secs = sum(preds[c]["seconds"] or 0 for c in have)
    lo, hi = bootstrap(f1, have)
    empty = [c for c in have if not truth[c]]
    row = {
        "candidate": name, "clips": len(have), "failed": failures,
        "taxonomy_f1": round(sum(f1.values()) / len(have), 3), "f1_lo": round(lo, 3), "f1_hi": round(hi, 3),
        "precision": round(tp / npred, 3) if npred else None, "recall": round(tp / ntrue, 3) if ntrue else None,
        "grouped_f1": round(sum(gf1.values()) / len(have), 3),
        **{f"recall_{k}": (round(a / b, 3) if b else None) for k, (a, b) in by_kind.items()},
        **{f"n_{k}": b for k, (a, b) in by_kind.items()},
        "families_per_video": round(npred / len(have), 2), "gt_families_per_video": round(ntrue / len(have), 2),
        "extra_on_empty_gt_clips": sum(len(preds[c]["families"]) for c in empty), "empty_gt_clips": len(empty),
        "usd_per_10s_intro": round(sum(preds[c]["cost_intro"] for c in have) / secs * 10, 5) if secs else None,
        "usd_per_10s_list": round(sum(preds[c]["cost_list"] for c in have) / secs * 10, 5) if secs else None,
        "usd_per_10s_nocache": round(sum(preds[c].get("cost_nocache", 0) for c in have) / secs * 10, 5) if secs else None,
        "api_s_per_10s": round(sum(preds[c]["api_s"] for c in have) / secs * 10, 2) if secs else None,
        "no_call_clips": sum(preds[c]["status"] == "no_frames" for c in have),
    }
    row["usd_per_hour_intro"] = round(row["usd_per_10s_intro"] * 360, 2) if row["usd_per_10s_intro"] is not None else None
    return row, f1


WHAT = {
    "DG": "Decisions API, 36 yes/no garment questions, 20 s clip (bench run as is: no garments if it called the video NOT_FASHION) [Chris, 4 Dec]",
    "DG-ungated": "same DG answers, garments kept on every clip (p(yes) >= 0.5)",
    "DGF": "Decisions API garments on the full-length video [Chris, 4 Dec]",
    "BG": "Gemini 3.8 Flash 1 fps, video type + garment list in one call [23 Nov baseline]",
    "AG": "Gemini 3.8 Flash agentic, video type + garment list in one call [23 Nov baseline]",
    "IH": "Inditex's own method: production prompt, one call PER IMAGE, human keyframes [your 1 Dec run]",
    "PRO": "Gemini 3.1 Pro draft the GT was corrected from (biased upwards; reference only)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    draft = load_draft()
    families_ok = set(draft.garments())
    truth, labels = gt(), gt_labels()
    clips = eval_clips(args.split)
    clip_csv = HERE / "inputs" / f"{args.split}_clips.csv"
    seconds = {r["clip_id"]: float(r["seconds"]) for r in csv.DictReader(clip_csv.open())} if clip_csv.exists() else {}

    cands, failures = new_candidates(args.split, seconds)
    keys = {f"garment_{re.sub(r'[^a-z0-9]+', '_', g.lower()).strip('_')}": g for g in sorted(families_ok)}
    existing = {"DG": bench_candidate(BENCH_NEW / "gemini_decision_garments" / "score.jsonl"),
                "DG-ungated": bench_candidate(BENCH_NEW / "gemini_decision_garments" / "score.jsonl", keys),
                "DGF": bench_candidate(BENCH_NEW / "gemini_decision_garments_full" / "score.jsonl"),
                "BG": bench_candidate(BENCH_OLD / "gemini_static_garments" / "score.jsonl"),
                "AG": bench_candidate(BENCH_OLD / "gemini_agentic_garments" / "score.jsonl"),
                "IH": ih_candidate(families_ok, seconds)}
    pro = {c: {"families": sorted(set(labels[c]["draft"]["families"]) & families_ok), "seconds": seconds.get(c),
               "cost_intro": 0.0, "cost_list": 0.0, "cost_nocache": 0.0, "api_s": 0.0, "status": "ok"}
           for c in clips if labels.get(c, {}).get("draft")}

    ind = inditex_labels()
    fashion = [c for c in clips if ind.get(c) != "NOT_FASHION"]
    order = [(n, cands[n], "new", CONFIG["inputs"][n]["what"]) for n in CONFIG["inputs"] if n in cands]
    order += [(n, v, "existing", WHAT[n]) for n, v in existing.items() if v]
    order += [("PRO", pro, "reference", WHAT["PRO"])]

    def table(subset):
        rows, f1s = [], {}
        for name, preds, group, what in order:
            row, f1 = score(name, preds, truth, subset, draft, failures.get(name, 0) if group == "new" else 0)
            if row:
                row = {"group": group, **row, "what": what}
                if group == "reference":
                    for k in ("usd_per_10s_intro", "usd_per_10s_list", "usd_per_10s_nocache", "api_s_per_10s",
                              "usd_per_hour_intro"):
                        row[k] = None
                rows.append(row)
                f1s[name] = f1
        return rows, f1s

    def write(path, rows):
        if rows:
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    out = HERE / "out" / args.split
    out.mkdir(parents=True, exist_ok=True)

    rows, f1s = table(fashion)
    write(out / "scores.csv", rows)

    covered = [c for c in fashion if all(c in v for n, v, g, _ in order if g == "existing")]
    same_rows, same_f1s = table(covered) if any(g == "existing" for _, _, g, _ in order) else ([], {})
    write(out / "scores_same_clips.csv", same_rows)

    groups = {"RUNWAYS_EVENTS": [c for c in fashion if ind[c] == "RUNWAYS_EVENTS"],
              "other fashion": [c for c in fashion if ind[c] != "RUNWAYS_EVENTS"],
              "NOT_FASHION (Henrique)": [c for c in clips if ind.get(c) == "NOT_FASHION"]}
    by_cat = []
    for gname, subset in groups.items():
        for r in table(subset)[0] if subset else []:
            by_cat.append({"clips_group": gname, "candidate": r["candidate"], "clips": r["clips"],
                           "taxonomy_f1": r["taxonomy_f1"], "f1_lo": r["f1_lo"], "f1_hi": r["f1_hi"],
                           "precision": r["precision"], "recall": r["recall"]})
    write(out / "by_video_type.csv", by_cat)


    pair_rows = []
    if "V" in f1s:
        for name, f1 in f1s.items():
            common_clips = [c for c in fashion if c in f1 and c in f1s["V"]]
            if name == "V" or not common_clips:
                continue
            m, lo, hi = paired(f1, f1s["V"], common_clips)
            pair_rows.append({"candidate": name, "vs": "V", "clips": len(common_clips), "mean_f1_diff": round(m, 3),
                              "lo": round(lo, 3), "hi": round(hi, 3),
                              "clear": "better" if lo > 0 else "worse" if hi < 0 else "within noise"})
        write(out / "paired_vs_V.csv", pair_rows)


    by_name = {r["candidate"]: r for r in rows}
    pool = [n for n in CONFIG["inputs"] if n in f1s and n not in ("H", "V2")]
    short_md, shortlist = [], []
    if pool:
        best = max(pool, key=lambda n: by_name[n]["taxonomy_f1"])
        tied = []
        for n in pool:
            common_clips = [c for c in fashion if c in f1s[n] and c in f1s[best]]
            m, lo, hi = paired(f1s[n], f1s[best], common_clips) if n != best else (0.0, 0.0, 0.0)
            if lo <= 0 <= hi:
                tied.append(n)
            short_md.append(f"- {n}: {by_name[n]['taxonomy_f1']:.3f}, minus best ({best}) {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                            f" -> {'cannot be told apart' if lo <= 0 <= hi else 'clearly worse'}; "
                            f"USD per 10 s billed {by_name[n]['usd_per_10s_intro']}, without cache discount "
                            f"{by_name[n]['usd_per_10s_nocache']}")


        cheap_billed = min(tied, key=lambda n: by_name[n]["usd_per_10s_intro"])
        cheap_nocache = min(tied, key=lambda n: by_name[n]["usd_per_10s_nocache"])
        shortlist = list(dict.fromkeys([cheap_nocache, cheap_billed, best] + (["V"] if "V" in pool else [])))
        short_md.append(f"- cheapest that cannot be told apart from the best: {cheap_nocache} without cache discount, "
                        f"{cheap_billed} as billed")
        (out / "shortlist.txt").write_text(" ".join(shortlist) + "\n")


    noise_md = []
    if "V" in f1s and "V2" in f1s:
        common_clips = [c for c in fashion if c in f1s["V"] and c in f1s["V2"]]
        m, lo, hi = paired(f1s["V2"], f1s["V"], common_clips)
        changed = sum(abs(f1s["V"][c] - f1s["V2"][c]) > 1e-9 for c in common_clips)
        noise_md = [f"Run-to-run noise (V repeated as V2, identical requests, {len(common_clips)} clips): Taxonomy F1 "
                    f"{by_name['V']['taxonomy_f1']:.3f} vs {by_name['V2']['taxonomy_f1']:.3f} (difference {m:+.3f} "
                    f"[{lo:+.3f}, {hi:+.3f}]); per-clip answer changed on {changed} clips."]


    cost_md = []
    for n in CONFIG["inputs"]:
        recs = [v for c, v in cands.get(n, {}).items() if c in fashion and v["status"] == "ok"]
        if not recs:
            continue
        pin, pcached, pout = CONFIG["prices"][CONFIG["model"]]["intro"]
        k = len(recs)
        text = sum(v["by_modality"].get("TEXT", 0) for v in recs) / k
        media = sum(sum(t for m_, t in v["by_modality"].items() if m_ != "TEXT") for v in recs) / k
        cached = sum(v["cached_tokens"] for v in recs) / k
        outp = sum(v["output_tokens"] for v in recs) / k
        think = sum(v["thinking_tokens"] for v in recs) / k
        total = (text + media - cached) * pin + cached * pcached + (outp + think) * pout
        text_cost = max(text - cached, 0) * pin + min(cached, text) * pcached
        cost_md.append(f"| {n} | {text:,.0f} | {media:,.0f} | {cached:,.0f} | {outp:,.0f} | {think:,.0f} | "
                       f"{text_cost / total:.0%} | {(outp + think) * pout / total:.0%} | ${total / 1e6:.4f} |")


    def front(rs, key):
        ok = [r for r in rs if r[key] is not None]
        return {r["candidate"] for r in ok if not any(
            (o[key] <= r[key] and o["taxonomy_f1"] >= r["taxonomy_f1"]) and
            (o[key] < r[key] or o["taxonomy_f1"] > r["taxonomy_f1"]) for o in ok if o is not r)}
    comparable = [r for r in rows if r["group"] != "reference" and r["candidate"] != "V2"]
    fc, ft = front(comparable, "usd_per_10s_intro"), front(comparable, "api_s_per_10s")
    strat = []
    for r in comparable:
        preds = dict((n, v) for n, v, *_ in order)[r["candidate"]]
        have = [c for c in fashion if c in preds]
        strat.append({"alias": r["candidate"], "name": r["what"],
                      "family": "Garment input, step 4 (same prompt, one call per video)" if r["group"] == "new"
                      else "Existing garment predictions (other prompts)",
                      "experiment": "2026-12-08_garments_step4" if r["group"] == "new" else "existing",
                      "approach": r["what"], "taxonomy_f1": r["taxonomy_f1"], "f1_lo": r["f1_lo"], "f1_hi": r["f1_hi"],
                      "precision": r["precision"], "recall": r["recall"], "grouped_f1": r["grouped_f1"],
                      "usd_per_10s": r["usd_per_10s_intro"], "usd_per_10s_nocache": r["usd_per_10s_nocache"],
                      "usd_per_hour": r["usd_per_hour_intro"],
                      "s_per_10s": r["api_s_per_10s"],
                      "cost_per_1000_videos": round(sum(preds[c]["cost_intro"] for c in have) / len(have) * 1000, 2),
                      "latency_s": round(sum(preds[c]["api_s"] for c in have) / len(have), 2),
                      "front_cost": r["candidate"] in fc, "front_time": r["candidate"] in ft,
                      "shortlist": r["candidate"] in shortlist, "clips": r["clips"]})
    write(out / "STRATEGIES_garments.csv", strat)

    write(out / "sweep_garments.csv", [{
        "alias": s["alias"], "model": "Gemini 3.8 Flash" if s["experiment"] != "existing" else "",
        "prompt": "Inditex tagging prompt + video note v2" if s["experiment"] != "existing" else "other",
        "settings": s["name"], "clips": s["clips"], "taxonomy_f1": s["taxonomy_f1"], "taxonomy_f1_low": s["f1_lo"],
        "taxonomy_f1_high": s["f1_hi"], "precision": s["precision"], "recall": s["recall"],
        "usd_per_1000": s["cost_per_1000_videos"], "usd_per_10s": s["usd_per_10s"],
        "usd_per_10s_nocache": s["usd_per_10s_nocache"], "mean_latency_s": s["latency_s"],
        "failed_requests": by_name[s["alias"]]["failed"], "on_front": s["front_cost"],
        "source": f"garments_step4_2026-12-08 ({args.split})"} for s in strat])


    blind_md = []
    blind_file = HERE / "blind" / "blind_hposada.csv"
    if blind_file.exists() and args.split == "dev":
        hb = {r["clip_id"]: sorted(g for g in r["garments"].split("|") if g)
              for r in csv.DictReader(blind_file.open()) if r["garments"] or r.get("nothing_to_tag") == "true"}
        bclips = [c for c in fashion if c in hb]
        jb = {json.loads(q.read_text())["clip_id"]: json.loads(q.read_text())["families"]
              for q in (HERE / "ref" / "garment_gt" / "labels_blind" / "jumeyer").glob("*.json")}

        def agree(ref, other, cs, grouped=False):
            g = (lambda x: draft.grouped(x)) if grouped else set
            return sum(set_f1(g(ref[c]), g(other[c])) for c in cs) / len(cs)
        blind_md += ["", f"## Blind check ({len(bclips)} dev fashion clips labelled by Hugo without any model answer)", ""]
        if bclips:
            blind_md.append(f"- GT (Juan Carlos, corrected drafts) vs Hugo blind: Taxonomy F1 {agree(hb, truth, bclips):.3f} "
                            f"(grouped {agree(hb, truth, bclips, True):.3f})")
            ov = [c for c in bclips if c in jb]
            if ov:
                blind_md.append(f"- Juan Carlos blind vs Hugo blind (two people, no model, {len(ov)} clips): "
                                f"{agree(hb, jb, ov):.3f} (grouped {agree(hb, jb, ov, True):.3f})")
            blind_md += ["", "Every input scored against Hugo's blind labels instead of the GT, same clips "
                         "(does the ranking hold?):", "",
                         "| candidate | clips | vs GT | vs Hugo blind | rank vs GT | rank vs blind |", "|---|---|---|---|---|---|"]
            sc = []
            for name, preds, group, _ in order:
                cs = [c for c in bclips if c in preds]
                if len(cs) < len(bclips) or name == "PRO":
                    continue
                sc.append((name, len(cs), sum(set_f1(truth[c], preds[c]["families"]) for c in cs) / len(cs),
                           sum(set_f1(hb[c], preds[c]["families"]) for c in cs) / len(cs)))
            rk_gt = {n: i + 1 for i, (n, *_) in enumerate(sorted(sc, key=lambda x: -x[2]))}
            rk_hb = {n: i + 1 for i, (n, *_) in enumerate(sorted(sc, key=lambda x: -x[3]))}
            blind_md += [f"| {n} | {k} | {a:.3f} | {b:.3f} | {rk_gt[n]} | {rk_hb[n]} |" for n, k, a, b in sc]
            write(out / "blind_check.csv", [{"candidate": n, "clips": k, "f1_vs_gt": round(a, 3),
                                             "f1_vs_hugo_blind": round(b, 3), "rank_vs_gt": rk_gt[n],
                                             "rank_vs_blind": rk_hb[n]} for n, k, a, b in sc])


    names = [r["candidate"] for r in rows]
    preds_by = {n: v for n, v, *_ in order}
    with (out / "per_clip.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "video_type", "inditex_type", "seconds", "gt"]
                   + [x for n in names for x in (f"{n}_f1", f"{n}_missed", f"{n}_extra")])
        for c in clips:
            line = [c, labels[c]["video_type"], ind.get(c), seconds.get(c), "|".join(truth[c])]
            for n in names:
                pr = preds_by[n].get(c)
                if pr is None:
                    line += ["", "", ""]
                    continue
                line += [round(set_f1(truth[c], pr["families"]), 3), "|".join(sorted(set(truth[c]) - set(pr["families"]))),
                         "|".join(sorted(set(pr["families"]) - set(truth[c])))]
            w.writerow(line)
    fam_counts = {}
    for c in fashion:
        for fam in truth[c]:
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
    with (out / "family_recall.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "kind", "gt_clips"] + names)
        for fam, n in sorted(fam_counts.items(), key=lambda x: -x[1]):
            line = [fam, kind(fam), n]
            for nm in names:
                pr = preds_by[nm]
                have = [c for c in fashion if c in pr and fam in truth[c]]
                line.append(round(sum(fam in pr[c]["families"] for c in have) / len(have), 2) if have else "")
            w.writerow(line)


    fmt = lambda v, d=3: "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    head = ["| group | candidate | clips | Taxonomy F1 [95%] | precision | recall | grouped F1 | recall clothing / "
            "footwear / accessories | families/video (GT) | USD per 10 s (billed / no cache discount / 2027 list) | "
            "API s per 10 s | what |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def md_rows(rs):
        return [f"| {r['group']} | **{r['candidate']}** | {r['clips']}{' (' + str(r['failed']) + ' failed)' if r['failed'] else ''}"
                f"{' (' + str(r['no_call_clips']) + ' no call)' if r['no_call_clips'] else ''} | "
                f"{r['taxonomy_f1']:.3f} [{r['f1_lo']:.2f}-{r['f1_hi']:.2f}] | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                f"{r['grouped_f1']:.3f} | {fmt(r['recall_clothing'], 2)} / {fmt(r['recall_footwear'], 2)} / "
                f"{fmt(r['recall_accessories'], 2)} | {r['families_per_video']} ({r['gt_families_per_video']}) | "
                f"{fmt(r['usd_per_10s_intro'], 5)} / {fmt(r['usd_per_10s_nocache'], 5)} / {fmt(r['usd_per_10s_list'], 5)} | "
                f"{fmt(r['api_s_per_10s'], 2)} | {r['what']} |"
                for r in rs]

    md = [f"# Step 4: garment extraction input, v3 {args.split} split", "",
          f"{len(clips)} ground-truth clips in v3 {args.split}; {len(fashion)} of them are fashion in Henrique's review "
          "(main table). Ground truth: Juan Carlos's garment GT (Gemini 3.1 Pro draft from 20 s video + human keyframes, "
          "family level corrected by hand; blind check on 10 clips: F1 0.75). It leans towards Gemini and towards video + "
          "keyframe inputs, so Decisions API rows are at a disadvantage. Family level only: attributes are not scored.",
          "", f"## Main: {len(fashion)} fashion clips (each candidate on the clips it has)", "", *head, *md_rows(rows)]
    if same_rows:
        md += ["", f"## Same {len(covered)} clips for every candidate (the fashion clips the existing predictions cover)",
               "", *head, *md_rows(same_rows)]
    if by_cat:
        md += ["", "## By Henrique's video type (Taxonomy F1 [95%], clips)", "",
               "| candidate | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
        for name in [r["candidate"] for r in rows]:
            cells = []
            for g in groups:
                hit = next((b for b in by_cat if b["clips_group"] == g and b["candidate"] == name), None)
                cells.append(f"{hit['taxonomy_f1']:.3f} [{hit['f1_lo']:.2f}-{hit['f1_hi']:.2f}], {hit['clips']}" if hit else "")
            md.append(f"| {name} | " + " | ".join(cells) + " |")
    if short_md:
        md += ["", "## Shortlist (rule fixed in PROTOCOL.md before any result)", "", *short_md, "",
               f"**{'Shortlist for test' if args.split == 'dev' else 'Recommendation (first) and shortlist'}: "
               f"{', '.join(shortlist)}**"]
    if noise_md:
        md += ["", *noise_md]
    md += blind_md
    if cost_md:
        md += ["", "## Where the money goes (mean per call, fashion clips; step 4b)", "",
               "| input | prompt text tokens | media tokens | cached | output | thinking | prompt text share of cost | "
               "output+thinking share | USD per call (intro) |", "|---|---|---|---|---|---|---|---|---|", *cost_md]
    if pair_rows:
        md += ["", "Paired against V (whole video), same clips, mean difference in per-clip F1 [95% bootstrap]:", ""]
        md += [f"- {r['candidate']}: {r['mean_f1_diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] -> {r['clear']} "
               f"({r['clips']} clips)" for r in pair_rows]
    md += ["", f"Clothing / footwear / accessories in the GT of these clips: {rows[0]['n_clothing']} / "
               f"{rows[0]['n_footwear']} / {rows[0]['n_accessories']} family occurrences.",
           "Cost: bench/prices.py rules (cached input at the cache price), USD per 10 s of video; BG/AG/DG include the "
           "video-type question they answer in the same call. IH: sum of its per-image calls. API time excludes local "
           "YOLO time. PRO: cost not recorded here (about $0.10 per clip with Gemini Pro, Juan Carlos)."]
    (out / "scores.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
