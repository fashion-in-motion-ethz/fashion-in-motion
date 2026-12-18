"""Cascade test: accept the cheap answer when it is confident, ask Gemini Flash again when it is not.

Stage 1 = D2-lean (Decisions API, two questions in one call, short 'about fashion?' option), already answered
for the 294 labelled dev+pool clips in out/two_stage_lean.jsonl: no new stage-1 calls. Its 5 category
probabilities are P(NOT_FASHION) and P(FASHION) x P(type); confidence = the probability of its final answer.

Stage 2 = Gemini 3.8 Flash on Vertex (Inditex project, gcloud login), same prompt as vdepalma's configs A/B,
for every clip whose stage-1 confidence is below --max-conf (default 0.95, so cutoffs up to 0.95 can be tested
from the same answers). Which categories the stage-2 prompt offers:
  scoped   if stage 1 is sure the video is fashion (P(fashion) >= --fashion-sure, default 0.9): only the 4 fashion
           types (NOT_FASHION would only be noise); otherwise all 5 categories (most uncertain clips are uncertain
           about fashion vs not, and many of them really are NOT_FASHION)
  top2     only the two most likely stage-1 categories, when those two hold >= --clear of the probability
           (default 0.8); other clips use the scoped answer. Shorter and narrower, but it can never fix a clip
           whose right answer is not one of the two.
Four variants = video processing x categories:
  agentic_scoped  agentic (= config A)          static_scoped  static, 1 frame/s (= config B)
  agentic_top2    agentic                       static_top2    static, 1 frame/s
Video type only: no garments (that task is independent of this routing test).

Never runs on the frozen test split. Resumable; records every answer with tokens, cost and latency.

    python pool_mining/cascade.py run --dry-run
    python pool_mining/cascade.py run                                  # all four variants
    python pool_mining/cascade.py run --variants static_scoped static_top2
    python pool_mining/cascade.py report                               # + experiments/cascade/summary.json
"""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_pool import CATS, DEFINITIONS, EXPERIMENTS, NOISE_TEST, ROOT, RUNWAY_RULE, freeze, load_jsonl  # noqa: E402

FASHION_TYPES = [c for c in CATS if c != "NOT_FASHION"]
from two_stage import fashion_only, gold_labels, macro_f1  # noqa: E402

STAGE1 = ROOT / "pool_mining" / "out" / "two_stage_lean.jsonl"
MODEL = "gemini-3.8-flash"
API_VERSION = "v1beta1"          # agentic processing exists only here (as bench/configs/_gemini_common.py)
FPS = 1
# Gemini 3.8 Flash, global endpoint, USD per 1M tokens (bench/prices.py, official price list 2026-11-23)
PRICE_2026 = (0.75, 3.75)        # input, output (introductory, until 2026-12-31)
PRICE_2027 = (1.50, 7.50)        # from 2027-01-01
VARIANTS = {"agentic_scoped": ("AGENTIC", "scoped"), "static_scoped": ("STATIC", "scoped"),
            "agentic_top2": ("AGENTIC", "top2"), "static_top2": ("STATIC", "top2")}
FALLBACK = {"agentic_top2": "agentic_scoped", "static_top2": "static_scoped"}


def prompt(options):
    """vdepalma's classification prompt (bench/configs/_gemini_common.py CLASSIFY), limited to `options`."""
    lines = ["You classify a short Instagram video for a fashion retailer. Fill every field of the JSON schema.", "",
             "video_type: the MAIN INTENT of the video, not only what is visible. One of:",
             *(f"- {t}: {q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items() if t in options)]
    if "NOT_FASHION" in options:
        lines.append(f"Test for NOT_FASHION: {NOISE_TEST}")
    if "FASHION_COMMENTARY" in options:
        lines.append(f"Runway rule: {RUNWAY_RULE}")
    return "\n".join(lines)


def schema(options):
    return {"type": "object", "properties": {"video_type": {"type": "string", "enum": list(options)}},
            "required": ["video_type"]}


# ------------------------------------------------------------------ stage 1
def stage1():
    """clip -> {pick, conf, probs (5-way), top2, latency, cost} from the D2-lean answers."""
    out = {}
    for r in load_jsonl(STAGE1):
        if r["status"] != "ok" or r["variant"] != "onecall_lean":
            continue
        a = r["answers"]
        pf, pt = a["is_fashion"]["probabilities"], a["fashion_type"]["probabilities"]
        probs = {"NOT_FASHION": pf["NOT_FASHION"], **{k: pf["FASHION"] * v for k, v in pt.items()}}
        pick = "NOT_FASHION" if a["is_fashion"]["choice"] == "NOT_FASHION" else a["fashion_type"]["choice"]
        top2 = sorted(probs, key=probs.get, reverse=True)[:2]
        out[r["clip_id"]] = {"pick": pick, "conf": probs[pick], "probs": probs, "top2": top2,
                             "p_fashion": pf["FASHION"],
                             "top2_mass": probs[top2[0]] + probs[top2[1]],
                             "latency": r["latency_s"], "cost": r["cost_usd"]}
    return out


# ------------------------------------------------------------------ stage 2
_client, _lock = None, threading.Lock()


def client():
    global _client
    with _lock:
        if _client is None:
            from google import genai
            from google.genai import types
            _client = genai.Client(enterprise=True, project=os.environ.get("GOOGLE_CLOUD_PROJECT", "itx-ethcolab-dev"),
                                   location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
                                   http_options=types.HttpOptions(api_version=API_VERSION))
    return _client


def ask(cid, variant, options):
    from google.genai import types
    processing, _ = VARIANTS[variant]
    video = types.Part(inline_data=types.Blob(data=(ROOT / "labelling" / "clips" / f"{cid}.mp4").read_bytes(),
                                              mime_type="video/mp4"),
                       media_processing=getattr(types.MediaProcessing, processing),
                       video_metadata=types.VideoMetadata(fps=FPS) if processing == "STATIC" else None)
    config = types.GenerateContentConfig(response_mime_type="application/json", response_json_schema=schema(options))
    rec = {"clip_id": cid, "variant": variant, "options": list(options), "model": MODEL,
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            resp = client().models.generate_content(model=MODEL, contents=[video, prompt(options)], config=config)
            break
        except Exception as e:                                   # 429 / 5xx / network: retry, then record
            if attempt == 3:
                return {**rec, "status": "api_error", "error": f"{type(e).__name__}: {e}"[:400]}
            time.sleep(2 ** attempt * 5)
    rec["latency_s"] = round(time.perf_counter() - t0, 2)
    u = resp.usage_metadata.model_dump(mode="json", exclude_none=True) if resp.usage_metadata else {}
    tin = u.get("prompt_token_count", 0) + u.get("tool_use_prompt_token_count", 0)
    tout = u.get("candidates_token_count", 0) + u.get("thoughts_token_count", 0)     # thinking is billed as output
    rec.update(input_tokens=tin, output_tokens=tout, thinking_tokens=u.get("thoughts_token_count", 0),
               cost_usd=round((tin * PRICE_2026[0] + tout * PRICE_2026[1]) / 1e6, 6),
               cost_usd_2027=round((tin * PRICE_2027[0] + tout * PRICE_2027[1]) / 1e6, 6))
    try:
        answer = (resp.parsed if isinstance(resp.parsed, dict) else json.loads(resp.text)).get("video_type")
    except Exception:                                            # noqa: BLE001 - billed but unusable
        answer = None
    rec.update(answer=answer, status="ok" if answer in options else "unusable")
    return rec


def options_for(s, mode, args):
    """Categories the stage-2 prompt offers for one clip (see the module docstring)."""
    if mode == "top2" and s["top2_mass"] >= args.clear:
        return tuple(s["top2"])
    return tuple(FASHION_TYPES) if s["p_fashion"] >= args.fashion_sure else tuple(CATS)


def jobs(args, s1):
    """(clip, variant, options) still to ask."""
    done = {(r["clip_id"], r["variant"]) for r in load_jsonl(args.out) if r["status"] in ("ok", "unusable")}
    todo = []
    for cid, s in sorted(s1.items()):
        if s["conf"] >= args.max_conf or not (ROOT / "labelling" / "clips" / f"{cid}.mp4").exists():
            continue
        for v in args.variants:
            if VARIANTS[v][1] == "top2" and s["top2_mass"] < args.clear:
                continue                                         # not two clear options: scoped answer is used
            if (cid, v) not in done:
                todo.append((cid, v, options_for(s, VARIANTS[v][1], args)))
    return todo


def cmd_run(args):
    s1 = stage1()
    todo = jobs(args, s1)
    low = sum(s["conf"] < args.max_conf for s in s1.values())
    clear = sum(s["conf"] < args.max_conf and s["top2_mass"] >= args.clear for s in s1.values())
    sure = sum(s["conf"] < args.max_conf and s["p_fashion"] >= args.fashion_sure for s in s1.values())
    est = len(todo) * 0.005                                      # ~$0.005 per Flash call (config A/B on dev)
    print(f"{len(s1)} clips with a stage-1 answer · {low} below confidence {args.max_conf}: {sure} surely fashion "
          f"(4 types), {low - sure} unsure about fashion (5 categories); {clear} with two clear options · "
          f"{len(todo)} calls to make · estimated ${est:.2f}")
    if args.dry_run or not todo:
        return
    freeze(args.out.stem, {
        "stage1": "D2-lean answers in out/two_stage_lean.jsonl (no new calls)", "model": MODEL,
        "api_version": API_VERSION, "endpoint": "Vertex AI, global", "variants": VARIANTS, "fps_static": FPS,
        "prompt_all_5": prompt(CATS), "schema_all_5": schema(CATS),
        "prompt_fashion_4": prompt(FASHION_TYPES), "schema_fashion_4": schema(FASHION_TYPES),
        "prompt_top2": "same prompt with only the two most likely stage-1 categories (+ their rules)",
        "scoped_rule": "4 fashion types if stage-1 P(fashion) >= fashion_sure, else all 5",
        "max_conf": args.max_conf, "clear_top2_mass": args.clear, "fashion_sure": args.fashion_sure,
        "clips": "labelled dev+pool clips (labelling/clips, first 20 s); never the test split",
        "gold": "labelling_checker/labels_checked (main labels)"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    with args.out.open("a") as f, cf.ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(ask, c, v, o) for c, v, o in todo]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            spent += rec.get("cost_usd", 0)
            print(f"\r{i}/{len(todo)} · ${spent:.2f}", end="")
    print(f"\ndone -> {args.out}")


# ------------------------------------------------------------------ report
def cmd_report(args):
    gold, s1 = gold_labels(), stage1()
    s2 = {(r["clip_id"], r["variant"]): r for r in load_jsonl(args.out) if r["status"] in ("ok", "unusable")}
    clips = sorted(c for c in s1 if c in gold)
    n = len(clips)
    gf = [c for c in clips if gold[c] != "NOT_FASHION"]

    def second(c, v):
        """Stage-2 answer for clip c under variant v (top2 falls back to open when not two clear options)."""
        if v in FALLBACK and s1[c]["top2_mass"] < args.clear:
            return s2.get((c, FALLBACK[v]))
        return s2.get((c, v))

    routes = {"D2-lean only (stage 1)": {c: (s1[c]["pick"], s1[c]["cost"], 0.0, s1[c]["latency"]) for c in clips}}
    missing = []
    for v in VARIANTS:
        for cut in args.cutoffs:
            route, ok = {}, True
            for c in clips:
                s = s1[c]
                if s["conf"] >= cut:
                    route[c] = (s["pick"], s["cost"], 0.0, s["latency"])
                    continue
                r = second(c, v)
                if r is None:
                    ok = False
                    break
                answer = r.get("answer") if r["status"] == "ok" else None
                route[c] = (answer or s["pick"], s["cost"] + r.get("cost_usd", 0), r.get("cost_usd_2027", 0),
                            s["latency"] + r.get("latency_s", 0))
            if ok:
                routes[f"D2-lean, Flash {v.replace('_', ' ')} <{cut}"] = route
            else:
                missing.append(f"{v} @ {cut}")

    base = routes["D2-lean only (stage 1)"]
    header = [f"{n} clips ({len(gf)} fashion, {n - len(gf)} not) · gold = reviewed labels · stage 1 = D2-lean", "",
              f"{'route':38s} {'exact':>6s} {'macroF1':>8s} {'fash/not':>9s} {'type|fash':>10s} "
              f"{'$/video':>9s} {'s/video':>8s}  vs stage 1: +fixed / -broke"]
    print("\n".join(header))
    rows, route_metrics = [], {}
    for name, r in routes.items():
        pairs = [(gold[c], r[c][0]) for c in clips]
        exact = sum(g == p for g, p in pairs) / n
        fash = sum((g == "NOT_FASHION") == (p == "NOT_FASHION") for g, p in pairs) / n
        type_f = sum(gold[c] == r[c][0] for c in gf) / len(gf)
        fixed = sum(r[c][0] == gold[c] != base[c][0] for c in clips)
        broke = sum(base[c][0] == gold[c] != r[c][0] for c in clips)
        line = (f"{name[:38]:38s} {exact:6.1%} {macro_f1(pairs):8.2f} {fash:9.1%} {type_f:10.1%} "
                f"{sum(r[c][1] for c in clips) / n:9.5f} {sum(r[c][3] for c in clips) / n:8.1f}  +{fixed} / -{broke}")
        print(line)
        rows.append(line)
        pos, neg = [c for c in clips if gold[c] != "NOT_FASHION"], [c for c in clips if gold[c] == "NOT_FASHION"]
        route_metrics[name] = {
            "accuracy": round(exact, 4), "macro_f1": round(macro_f1(pairs), 4), "fashion_vs_not_accuracy": round(fash, 4),
            "cost_per_video_positive_usd": round(sum(r[c][1] for c in pos) / len(pos), 6),
            "cost_per_video_negative_usd": round(sum(r[c][1] for c in neg) / len(neg), 6),
            "mean_latency_s": round(sum(r[c][3] for c in clips) / n, 2), "clips": n,
            "fixed_vs_stage1": fixed, "broke_vs_stage1": broke, **fashion_only(pairs)}
    extra = ["", "stage-2 alone on the re-routed clips (stage-1 confidence below the cutoff):"]
    for cut in args.cutoffs:
        low = [c for c in clips if s1[c]["conf"] < cut]
        parts = [f"stage 1 {sum(s1[c]['pick'] == gold[c] for c in low)}/{len(low)}"]
        for v in VARIANTS:
            rs = [second(c, v) for c in low]
            if all(rs):
                parts.append(f"{v} {sum((r.get('answer') == gold[c]) for r, c in zip(rs, low))}/{len(low)}")
        extra.append(f"  cutoff {cut}: {len(low)} clips re-routed ({len(low) / n:.0%}) · " + " · ".join(parts))
    clear = [c for c in clips if s1[c]["conf"] < max(args.cutoffs) and s1[c]["top2_mass"] >= args.clear]
    extra.append(f"top-2 prompt: right answer among the two options on "
                 f"{sum(gold[c] in s1[c]['top2'] for c in clear)}/{len(clear)} clear clips (its ceiling)")
    if missing:
        extra.append("not answered yet: " + ", ".join(missing))
    paid = [r for r in s2.values()]
    if paid:
        c26 = sum(r.get("cost_usd", 0) for r in paid)
        c27 = sum(r.get("cost_usd_2027", 0) for r in paid)
        extra.append(f"stage-2 spend so far: ${c26:.2f} ({len(paid)} calls; ${c27:.2f} at 2027 prices) · "
                     "$/video above = 2026 prices, stage 1 + stage 2 when re-routed")
    print("\n".join(extra))

    if (EXPERIMENTS / args.out.stem / "frozen.json").exists():
        target = EXPERIMENTS / args.out.stem / "summary.json"
        summary = json.loads(target.read_text()) if target.exists() else {}
        ids = sorted({c for c, _ in s2})
        st = args.out.stat()
        utc = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="seconds")
        summary.update({
            "experiment": args.out.stem,
            "what": "cascade: D2-lean answer kept when confident, else Gemini 3.8 Flash (agentic / static; scoped "
                    "categories or only the top 2) on the 294 labelled dev+pool clips",
            "script": "pool_mining/cascade.py run; report",
            "run_utc": summary.get("run_utc") or [utc(getattr(st, "st_birthtime", st.st_mtime)), utc(st.st_mtime)],
            "data": {"clips": n, "stage2_clips": len(ids), "gold": "reviewed labels (labelling_checker/labels_checked)",
                     "stage2_clip_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()},
            "results_table": header + rows, "notes": extra, "route_metrics": route_metrics,
            "cost_usd": round(sum(r.get("cost_usd", 0) for r in s2.values()), 2),
            "raw_answers": f"{args.out.relative_to(ROOT)} (local only)"})
        target.write_text(json.dumps(summary, indent=1))
        print(f"-> {target.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=ROOT / "pool_mining" / "out" / "cascade.jsonl")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    r.add_argument("--max-conf", type=float, default=0.95, help="ask stage 2 for clips below this confidence")
    r.add_argument("--clear", type=float, default=0.8, help="top-2 prompt only when the top two hold this much")
    r.add_argument("--fashion-sure", type=float, default=0.9,
                   help="stage-1 P(fashion) from which the scoped prompt offers only the 4 fashion types")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("report", parents=[common])
    s.add_argument("--cutoffs", nargs="+", type=float, default=[0.8, 0.9, 0.95])
    s.add_argument("--clear", type=float, default=0.8)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    main()
