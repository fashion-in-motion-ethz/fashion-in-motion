import argparse
import csv
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

from common import CONFIG, HERE, clip_path, gt, inditex_labels, load_draft, price, splits, splits_v3

PLAN = HERE / "inputs" / "test_pipeline_plan.csv"
CLIPS_A = HERE / "inputs" / "test_pipeline_clips.csv"
TEST_CLIPS = HERE / "inputs" / "test_clips.csv"
RES_V = HERE / "results" / "test" / "V.jsonl"
RES_A = HERE / "results" / "test_pipeline" / "V.jsonl"
RES_B = HERE / "results" / "test" / "BG23.jsonl"
BENCH_SNAPSHOT = HERE / "ref" / "bench_2311"
BG_COMMIT = "acaab098168e545ec9a9b924adf6a7065d35dc30"
BG_FROZEN_2311 = (HERE.parent / "labels_github" / "bench" / "experiments" / "2026-11-23_dev_baseline"
                  / "gemini_static_garments" / "frozen.json")
TO_PROMPT_V2 = {"RUNWAYS_EVENTS": "FASHION_COMMENTARY"}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def utc(t=None):
    return datetime.datetime.fromtimestamp(t or time.time(), datetime.timezone.utc).isoformat(timespec="seconds")


def latest_ok(path):
    out = {}
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("status") in ("ok", "no_frames"):
                out[r["clip_id"]] = r
    return out


def passes_r1(r1, cid):
    return r1[cid][0] not in (None, "NOT_FASHION")


def plan(_args):
    r1 = module("8_pipeline.py", "pipeline").stage1_answers("R1")
    sp, ind, truth = splits_v3(), inditex_labels(), gt()
    used = {r["clip_id"]: r["video_type"] for r in read_csv(TEST_CLIPS)}
    rows, reused = [], 0
    for cid in sorted(c for c in sp if sp[c] == "test"):
        if not passes_r1(r1, cid):
            continue
        typ = TO_PROMPT_V2.get(r1[cid][0], r1[cid][0])
        if used.get(cid) == typ:
            reused += 1
            continue
        if cid not in truth and ind[cid] != "NOT_FASHION":
            continue
        rows.append({"clip_id": cid, "r1_type": r1[cid][0], "preface_type": typ,
                     "test_preface_type": used.get(cid, ""), "henrique_type": ind[cid],
                     "in_garment_gt": cid in truth,
                     "why": "type differs from the test run" if cid in used else "not-fashion leak, no answer yet"})
    write_csv(PLAN, rows)
    c = Counter(r["why"] for r in rows)
    print(f"{PLAN.relative_to(HERE)}: {len(rows)} calls needed ({dict(c)}); {reused} passed clips reuse the test answer "
          f"(same request)")


def seconds_of(path, known):
    if path.stem in known:
        return float(known[path.stem])
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(path)], capture_output=True, text=True).stdout.strip()
        return float(out)
    except (FileNotFoundError, ValueError):
        import imageio_ffmpeg
        return float(imageio_ffmpeg.count_frames_and_secs(str(path))[1])


def download(_args):
    c0 = module("0_collect_clips.py", "collect")
    sp = splits()
    out = HERE / "clips"
    out.mkdir(exist_ok=True)
    plan_rows = read_csv(PLAN)
    need = [r["clip_id"] for r in plan_rows if clip_path(r["clip_id"]) is None]
    print(f"{len(plan_rows)} clips in the plan, {len(plan_rows) - len(need)} already on disk, {len(need)} to cut "
          f"(first 20 s, the labelling notebook's command)")
    if need:
        ffmpeg = c0.ffmpeg_exe()
        for k, cid in enumerate(need, 1):
            ok, err = c0.make_clip(ffmpeg, sp[cid]["url"], out / f"{cid}.mp4")
            print(f"[{k}/{len(need)}] {cid[:8]} " + ("ok" if ok else f"FAILED {err}"))
    known = {r["clip_id"]: r["seconds"] for r in read_csv(TEST_CLIPS)}
    rows = []
    for r in plan_rows:
        q = clip_path(r["clip_id"])
        if q is None:
            print(f"{r['clip_id'][:8]}: no clip, left out (reported by score)")
            continue
        rows.append({"clip_id": r["clip_id"], "seconds": round(seconds_of(q, known), 3),
                     "path": str(q.relative_to(HERE.parent)), "video_type": r["preface_type"]})
    write_csv(CLIPS_A, rows)
    print(f"{CLIPS_A.relative_to(HERE)}: {len(rows)} clips ready for  $PY 3_tag.py --split test_pipeline --inputs V")


def bg(args):
    sys.path.insert(0, str(BENCH_SNAPSHOT))
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "itx-ethcolab-dev")
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
    from bench.configs import gemini_static_garments as cfg
    from bench.result import Clip
    if cfg.FROZEN != json.loads(BG_FROZEN_2311.read_text())["frozen"]:
        raise SystemExit("the BG prompt or schema differs from the 23 Nov run: stopped, nothing sent")
    ind = inditex_labels()
    rows = read_csv(TEST_CLIPS)
    done = set()
    if RES_B.exists():
        done = {r["clip_id"] for r in map(json.loads, RES_B.read_text().splitlines()) if not r.get("error")}
    todo = [r for r in rows if r["clip_id"] not in done][: args.limit]
    clips = []
    for r in todo:
        path = (HERE.parent / r["path"]).resolve()
        if not path.exists():
            raise SystemExit(f"missing clip file {path}")
        clips.append(Clip(clip_id=r["clip_id"], category=ind[r["clip_id"]],
                          positive=ind[r["clip_id"]] != "NOT_FASHION", duration_s=float(r["seconds"]), url="",
                          path=str(path)))
    pin, _, pout = CONFIG["prices"][CONFIG["model"]]["intro"]
    est = sum(u["input_tokens"] * pin + u["output_tokens"] * pout
              for u in (cfg.estimate_usage(c) for c in clips)) / 1e6
    print(f"BG = 23 Nov config gemini_static_garments (commit {BG_COMMIT[:7]}); prompt and schema identical to the "
          f"23 Nov frozen.json.\n{len(rows)} test clips, {len(done)} done, {len(clips)} to do; estimate "
          f"${est:.2f} (intro price, no cache)")
    from google.genai import types
    types.Part(inline_data=types.Blob(data=b"", mime_type="video/mp4"),
               media_processing=types.MediaProcessing.STATIC, video_metadata=types.VideoMetadata(fps=1))
    if args.dry_run or not clips:
        print("dry run: nothing sent." if args.dry_run else "nothing to do.")
        return

    def one(clip):
        row = {"config": "gemini_static_garments", "alias": "BG", "clip_id": clip.clip_id, "category": clip.category,
               "positive": clip.positive, "duration_s": clip.duration_s, "input": clip.input_mode, "run": 0,
               "git": {"commit": BG_COMMIT, "dirty": False,
                       "how": "git archive snapshot ref/bench_2311, called by 9_final_checks.py"},
               "started": time.time()}
        row["started_utc"] = utc(row["started"])
        try:
            row.update(asdict(cfg.predict(clip)), error=None, http_status=None)
        except Exception as e:
            row.update(video_type=None, garments=[], latency_s=None, usage={}, raw={}, invalid=None,
                       request=getattr(e, "request", {}), error=f"{type(e).__name__}: {e}",
                       http_status=getattr(e, "code", None))
        row["ended"] = time.time()
        row["ended_utc"] = utc(row["ended"])
        return row

    s4 = module("4_score.py", "score4")
    lock, ok, bad, cost, t0 = threading.Lock(), 0, 0, 0.0, time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, c) for c in clips]
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            c = s4.bench_usage_cost(row["usage"], "intro") if row["usage"] else 0.0
            ok, bad, cost = ok + (not row["error"]), bad + bool(row["error"]), cost + c
            with lock:
                RES_B.parent.mkdir(parents=True, exist_ok=True)
                with RES_B.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            note = row["error"] or row["invalid"] or ""
            print(f"[{k}/{len(clips)}] {row['clip_id'][:8]} {'ok   ' if not row['error'] else 'ERROR'} "
                  f"{str(row['video_type']):20s} {len(row['garments']):2d} families  "
                  f"{row['latency_s'] or 0:5.1f}s  ${c:.4f}  {str(note)[:100]}")
    print(f"\n{ok} ok, {bad} errors, {time.perf_counter() - t0:.0f}s, about ${cost:.2f} (intro price)."
          + (" Run the same command again to retry the errors." if bad else ""))


def score(_args):
    s4, m8 = module("4_score.py", "score4"), module("8_pipeline.py", "pipeline")
    r1 = m8.stage1_answers("R1")
    truth, ind, sp = gt(), inditex_labels(), splits_v3()
    model = CONFIG["model"]
    test = sorted(c for c in sp if sp[c] == "test")
    fashion = [c for c in test if ind[c] != "NOT_FASHION"]
    scored = [c for c in fashion if c in truth]
    V, A = latest_ok(RES_V), latest_ok(RES_A)
    plan_rows = {r["clip_id"]: r for r in read_csv(PLAN)}
    md = ["# Two final checks on test (rules: PROTOCOL.md, written before running)", "",
          f"v3 test split: {len(test)} clips, {len(fashion)} fashion (Henrique's labels), {len(scored)} of them with "
          "garment GT. Garment score = Taxonomy F1 (mean per-clip set F1, family level), 95% bootstrap range; "
          "paired range = bootstrap of the per-clip difference (4_score.py functions).", ""]
    csv_rows = []

    md += ["## Check A: the real pipeline (stage 1 = Vassili's R1, its video type given to the tagger)", ""]
    if not A:
        md += ["Not run yet (results/test_pipeline/V.jsonl missing).", ""]
    else:
        fz = [json.loads(q.read_text())["sha256"] if q.exists() else None
              for q in (RES_A.parent / "frozen.json", RES_V.parent / "frozen.json")]
        missing = sorted(c for c in plan_rows if c not in A)
        real, off = {}, {}
        for c in scored:
            off[c] = V[c]["families"] if passes_r1(r1, c) else []
            real[c] = ([] if not passes_r1(r1, c) else
                       (A[c]["families"] if c in A else None) if c in plan_rows else V[c]["families"])
        have = [c for c in scored if real[c] is not None]
        f_real = {c: s4.set_f1(truth[c], real[c]) for c in have}
        f_off = {c: s4.set_f1(truth[c], off[c]) for c in have}
        m_real, m_off = sum(f_real.values()) / len(have), sum(f_off.values()) / len(have)
        lo, hi = s4.bootstrap(f_real, have)
        d, dlo, dhi = s4.paired(f_real, f_off, have)
        changed = [c for c in have if c in plan_rows]
        n_new_list = sum(set(real[c]) != set(off[c]) for c in changed)
        better = sum(f_real[c] > f_off[c] for c in changed)
        worse = sum(f_real[c] < f_off[c] for c in changed)
        leaks = [c for c in test if ind[c] == "NOT_FASHION" and passes_r1(r1, c)]
        leak_f = {c: A[c]["families"] if c in A else (V[c]["families"] if c in V and c not in plan_rows else None)
                  for c in leaks}
        leak_have = [c for c in leaks if leak_f[c] is not None]
        with_any = [c for c in leak_have if leak_f[c]]
        fam_count = Counter(f for c in leak_have for f in leak_f[c])
        cost_a = sum(price(model, r, "intro") for r in A.values() if r["status"] == "ok")
        verdict_a = ("the video type given to the tagger changes the garments (paired range excludes 0)"
                     if dlo > 0 or dhi < 0 else "no measurable effect of the video type given to the tagger "
                     "(paired range includes 0)")
        md += [f"- Same prompt and settings as the test run: {'yes' if fz[0] and fz[0] == fz[1] else 'NO'} "
               "(results/test_pipeline/frozen.json = results/test/frozen.json).",
               f"- New calls: {len(A)} answers for {len(plan_rows)} planned clips"
               + (f"; missing: {', '.join(c[:8] for c in missing)}" if missing else "") + f"; cost ${cost_a:.2f}.",
               f"- **Real pipeline, garment score on {len(have)} fashion clips: {m_real:.3f} [{lo:.3f}-{hi:.3f}]** "
               f"(offline estimate on the same clips {m_off:.3f}; paired difference {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]).",
               f"- Verdict (rule): {verdict_a}.",
               f"- {len(changed)} clips got a different video type than in the test run: the garment list changed on "
               f"{n_new_list}; the score went up on {better}, down on {worse}.",
               f"- Not-fashion videos R1 lets through: {len(leaks)} of {sum(ind[c] == 'NOT_FASHION' for c in test)}. "
               f"Tagged: {len(leak_have)}; **with at least one garment: {len(with_any)}**, "
               f"{sum(len(leak_f[c]) for c in leak_have) / max(len(leak_have), 1):.1f} garments per video on average "
               f"(junk rows in the inventory). Most frequent: "
               + ", ".join(f"{f} {n}" for f, n in fam_count.most_common(6)) + ".", ""]
        csv_rows.append({"check": "A real pipeline", "candidate": "R1 -> V (stage-1 type in preface)",
                         "clips": len(have), "garment_f1": round(m_real, 3), "lo": round(lo, 3), "hi": round(hi, 3),
                         "compared_to": "offline R1 + V", "diff": round(d, 3), "diff_lo": round(dlo, 3),
                         "diff_hi": round(dhi, 3), "verdict": verdict_a})

    md += ["## Check B: the 23 Nov one-call method (BG) vs the whole video (V)", ""]
    if not RES_B.exists():
        md += ["Not run yet (results/test/BG23.jsonl missing).", ""]
    else:
        latest = {}
        for r in map(json.loads, RES_B.read_text().splitlines()):
            if r["clip_id"] not in latest or latest[r["clip_id"]].get("error"):
                latest[r["clip_id"]] = r
        ok = {c: r for c, r in latest.items() if not r.get("error") and not r.get("invalid")}
        failed = {c: (r.get("error") or r.get("invalid"))[:80] for c, r in latest.items() if c not in ok}
        common = [c for c in scored if c in ok and c in V]
        f_bg = {c: s4.set_f1(truth[c], ok[c]["garments"]) for c in common}
        f_v = {c: s4.set_f1(truth[c], V[c]["families"]) for c in common}
        m_bg, m_v = sum(f_bg.values()) / len(common), sum(f_v.values()) / len(common)
        (blo, bhi), (vlo, vhi) = s4.bootstrap(f_bg, common), s4.bootstrap(f_v, common)
        d, dlo, dhi = s4.paired(f_bg, f_v, common)

        def pooled(pred):
            tp = sum(len(set(truth[c]) & set(pred[c])) for c in common)
            return tp / max(sum(len(pred[c]) for c in common), 1), tp / max(sum(len(truth[c]) for c in common), 1)
        p_bg, r_bg = pooled({c: ok[c]["garments"] for c in common})
        p_v, r_v = pooled({c: V[c]["families"] for c in common})
        secs = sum(float(V[c]["seconds"]) for c in common)
        usd_h = {"BG": sum(s4.bench_usage_cost(ok[c]["usage"], "intro") for c in common) / secs * 3600,
                 "V": sum(price(model, V[c], "intro") for c in common) / secs * 3600}
        usd_h_nc = {"BG": sum(s4.bench_usage_cost({**ok[c]["usage"], "cached_content_token_count": 0}, "intro")
                              for c in common) / secs * 3600,
                    "V": sum(price(model, {**V[c], "cached_tokens": 0}, "intro") for c in common) / secs * 3600}
        nf_calls = sum(ok[c]["video_type"] == "NOT_FASHION" for c in common)
        empty = sum(not ok[c]["garments"] for c in common)
        verdict_b = ("V stays, BG ruled out: worse on test (paired range below 0)" if dhi < 0 else
                     "BG better and cheaper (paired range above 0)" if dlo > 0 else
                     "BG cannot be told apart from V on garment families (paired range includes 0): cheaper option, "
                     "but families only, no attributes")
        md += [f"- {len(latest)} clips called, {len(ok)} usable answers"
               + (f"; failed or blocked: {len(failed)} ({'; '.join(f'{c[:8]} {e}' for c, e in failed.items())})"
                  if failed else "") + ".",
               f"- Same {len(common)} fashion clips for both:", "",
               "| method | garment score [95%] | precision | recall | USD per hour of video (billed / no cache) |",
               "|---|---|---|---|---|",
               f"| V: whole video, Inditex's prompt (test run) | {m_v:.3f} [{vlo:.3f}-{vhi:.3f}] | {p_v:.2f} | "
               f"{r_v:.2f} | {usd_h['V']:.2f} / {usd_h_nc['V']:.2f} |",
               f"| BG: 23 Nov one call, type + families | {m_bg:.3f} [{blo:.3f}-{bhi:.3f}] | {p_bg:.2f} | {r_bg:.2f} "
               f"| {usd_h['BG']:.2f} / {usd_h_nc['BG']:.2f} |", "",
               f"- **Paired difference BG - V: {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]. Verdict (rule): {verdict_b}.**",
               f"- BG called {nf_calls} of these fashion videos NOT_FASHION (its prompt then empties the list); "
               f"{empty} got an empty list.", ""]
        to_group = {f: g for g, fs in load_draft().FAMILY_GROUPS.items() for f in fs}
        pred = {"V": {c: V[c]["families"] for c in common}, "BG": {c: ok[c]["garments"] for c in common}}
        wrong = {n: Counter(f for c in common for f in set(pred[n][c]) - set(truth[c])) for n in pred}
        miss = {n: Counter(f for c in common for f in set(truth[c]) - set(pred[n][c])) for n in pred}

        def grouped(n):
            return sum(s4.set_f1({to_group.get(f, f) for f in truth[c]}, {to_group.get(f, f) for f in pred[n][c]})
                       for c in common) / len(common)

        def recall_kind(n, k):
            g = [(c, f) for c in common for f in truth[c] if s4.kind(f) == k]
            return sum(f in pred[n][c] for c, f in g) / len(g)
        f_e2e = {c: s4.set_f1(truth[c], ok[c]["garments"] if passes_r1(r1, c) else []) for c in common}
        e_lo, e_hi = s4.bootstrap(f_e2e, common)
        share = sum(passes_r1(r1, c) for c in test) / len(test)
        c1 = m8.stage1_cost()["R1"]
        per1000 = {"V": c1 + share * sum(price(model, V[c], "intro") for c in common) / len(common) * 1000,
                   "BG": c1 + share * sum(s4.bench_usage_cost(ok[c]["usage"], "intro") for c in common)
                   / len(common) * 1000}
        top = lambda cnt: ", ".join(f"{f} {n}" for f, n in cnt.most_common(4))
        md += ["### How the two differ (description, not part of the rule)", "",
               "| | V: whole video, Inditex's prompt | BG: 23 Nov one call |", "|---|---|---|",
               f"| garments listed per video (answer key: {sum(len(truth[c]) for c in common) / len(common):.2f}) | "
               f"{sum(len(pred['V'][c]) for c in common) / len(common):.2f} | "
               f"{sum(len(pred['BG'][c]) for c in common) / len(common):.2f} |",
               f"| listed but not in the answer key (total) | {sum(wrong['V'].values())} | {sum(wrong['BG'].values())} |",
               f"| in the answer key but missed (total) | {sum(miss['V'].values())} | {sum(miss['BG'].values())} |",
               "| recall clothing / footwear / accessories | " + " | ".join(
                   " / ".join(f"{recall_kind(n, k):.2f}" for k in ("clothing", "footwear", "accessories"))
                   for n in ("V", "BG")) + " |",
               f"| grouped F1 (look-alike families merged) | {grouped('V'):.3f} | {grouped('BG'):.3f} |",
               f"| most often listed wrongly | {top(wrong['V'])} | {top(wrong['BG'])} |",
               f"| most often missed | {top(miss['V'])} | {top(miss['BG'])} |",
               f"| whole pipeline after R1, garment score | see check A | {sum(f_e2e.values()) / len(common):.3f} "
               f"[{e_lo:.3f}-{e_hi:.3f}] (BG gets no type from R1) |",
               f"| USD per 1,000 videos, R1 + tagger (intro, billed) | {per1000['V']:.2f} | {per1000['BG']:.2f} |",
               f"| Inditex's 87,198 videos (intro, billed) | ~${per1000['V'] * 87.198:.0f} | "
               f"~${per1000['BG'] * 87.198:.0f} |", "",
               "Reading: V lists fewer garments and is rarely wrong, but misses more; BG lists more, misses less, and "
               "about a third of what it lists is not in the answer key. The answer key was drafted by Gemini Pro "
               "with the same Inditex prompt as V and then corrected by hand, so it shares V's conventions: this "
               "comparison leans towards V. Labels made without any model (blind check) are the fair tie-breaker.", ""]
        csv_rows.append({"check": "B 23 Nov one call", "candidate": "BG", "clips": len(common),
                         "garment_f1": round(m_bg, 3), "lo": round(blo, 3), "hi": round(bhi, 3),
                         "compared_to": "V", "diff": round(d, 3), "diff_lo": round(dlo, 3), "diff_hi": round(dhi, 3),
                         "verdict": verdict_b})
    (HERE / "out" / "final_checks.md").write_text("\n".join(md) + "\n")
    if csv_rows:
        write_csv(HERE / "out" / "final_checks.csv", csv_rows)
    print("\n".join(md))


def chart(_args):
    import base64
    r5, s4 = module("5_report.py", "report5"), module("4_score.py", "score4")
    rows = [r for r in read_csv(HERE / "out" / "test" / "scores.csv")
            if r["group"] == "new" and r["candidate"] in ("V", "P4", "VP4")]
    b = {r["check"]: r for r in read_csv(HERE / "out" / "final_checks.csv")}["B 23 Nov one call"]
    truth, ind, V = gt(), inditex_labels(), latest_ok(RES_V)
    B = {}
    for r in map(json.loads, RES_B.read_text().splitlines()):
        B[r["clip_id"]] = r
    common = [c for c, r in B.items() if not r.get("error") and not r.get("invalid") and c in V and c in truth
              and ind[c] != "NOT_FASHION"]
    secs = sum(float(V[c]["seconds"]) for c in common)
    nocache = sum(s4.bench_usage_cost({**B[c]["usage"], "cached_content_token_count": 0}, "intro") for c in common)
    rows.append({"group": "existing", "candidate": "BG", "taxonomy_f1": b["garment_f1"], "f1_lo": b["lo"],
                 "f1_hi": b["hi"], "usd_per_10s_nocache": nocache / secs * 10, "usd_per_10s_intro": ""})
    fewer = [f"{r['candidate']} {r['clips']}" for r in rows if r.get("clips") and int(r["clips"]) != len(common)]
    uri = r5.chart_cost(rows, f"Garment tagging on {len(common)} test fashion clips"
                              + (f" ({', '.join(fewer)}: Google's filter blocked the rest)" if fewer else "")
                              + ": cost vs score. BG = the 23 Nov one-call prompt")
    out = HERE / "out" / "chart_final_garments_test.png"
    out.write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    print(f"{out.relative_to(HERE)}: V, P4, VP4 (test run) + BG (check B), {len(common)} clips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["plan", "download", "bg", "score", "chart"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=CONFIG["workers"])
    args = ap.parse_args()
    {"plan": plan, "download": download, "bg": bg, "score": score, "chart": chart}[args.step](args)


if __name__ == "__main__":
    main()
