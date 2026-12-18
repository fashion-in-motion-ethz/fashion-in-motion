import argparse
import csv
import datetime
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import CONFIG, HERE, frames, frames_dir_name, load_draft

DONE = {"ok", "no_frames"}


def load_done(path):
    if not path.exists():
        return set()
    return {r["clip_id"] for r in map(json.loads, path.read_text().splitlines()) if r.get("status") in DONE}


def freeze(split, draft, system, model, note=None, thinking=None):
    frozen = {"model": model, "temperature": 0.0, "prompt_version": draft.PROMPT_VERSION,
              "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
              "preface": draft.PREFACE, "what": draft.WHAT, "final_text": draft.FINAL_TEXT,
              "inputs": CONFIG["inputs"], "image_max_edge_px": CONFIG["image_max_edge_px"],
              "draft_py_sha256": hashlib.sha256((HERE / CONFIG["draft_py"]).read_bytes()).hexdigest()}
    if note:
        frozen["note"] = note
    if thinking:
        frozen["thinking_level"] = thinking
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    path = HERE / "results" / split / "frozen.json"
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise SystemExit(f"{path}: the prompt or settings changed since the first run.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sha256": digest, "frozen_at_utc": datetime.datetime.now(
        datetime.timezone.utc).isoformat(timespec="seconds"), "frozen": frozen}, indent=1, ensure_ascii=False))


def make_contents(draft):
    def contents(cid, clip, source):
        from google.genai import types
        parts = [types.Part(text=draft.user_text(clip, source))]
        if source in ("video", "both"):
            parts.append(types.Part(inline_data=types.Blob(data=clip["video"].read_bytes(), mime_type="video/mp4")))
        if source in ("keyframes", "both"):
            for q in clip["keyframes"]:
                parts += [types.Part(text=f"Frame at {q.stem.split('_t')[-1]}:"),
                          types.Part(inline_data=types.Blob(data=q.read_bytes(), mime_type="image/jpeg"))]
        parts.append(types.Part(text=draft.FINAL_TEXT))
        return [types.Content(role="user", parts=parts)]
    return contents


def estimate(jobs, model):
    e = CONFIG["estimate"]
    pin, _, pout = CONFIG["prices"][model]["intro"]
    rows = {}
    for name, cid, clip, source in jobs:
        if clip is None:
            continue
        tin = e["text_tokens"] + (e["video_tokens_per_s"] * clip["seconds"] if source in ("video", "both") else 0)
        tin += e["image_tokens"] * (len(clip["keyframes"]) if source != "video" else 0)
        r = rows.setdefault(name, {"calls": 0, "tin": 0})
        r["calls"] += 1
        r["tin"] += tin
    total_lo = total_hi = 0
    print(f"{'input':6s} {'calls':>5s} {'input tok/call':>14s} {'USD low':>8s} {'USD high':>8s}   (intro price, no cache)")
    for name, r in rows.items():
        lo = (r["tin"] * pin + r["calls"] * e["output_tokens_low"] * pout) / 1e6
        hi = (r["tin"] * pin + r["calls"] * e["output_tokens_high"] * pout) / 1e6
        total_lo, total_hi = total_lo + lo, total_hi + hi
        print(f"{name:6s} {r['calls']:5d} {r['tin'] / r['calls']:14,.0f} {lo:8.2f} {hi:8.2f}")
    print(f"{'total':6s} {sum(r['calls'] for r in rows.values()):5d} {'':14s} {total_lo:8.2f} {total_hi:8.2f}"
          + ("   (list price from 2027 = 2x)" if CONFIG["prices"][model]["list"] != CONFIG["prices"][model]["intro"] else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--inputs", default=",".join(CONFIG["inputs"]))
    ap.add_argument("--limit", type=int, help="at most this many clips per input")
    ap.add_argument("--workers", type=int, default=CONFIG["workers"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--note", help="prompt variant: text file added inside the video note, before Inditex's text")
    ap.add_argument("--tag", help="name of the prompt variant: answers go to results/<split>_<tag>")
    ap.add_argument("--model", default=CONFIG["model"], choices=[m for m in CONFIG["prices"] if "decision" not in m])
    ap.add_argument("--thinking", choices=["LOW", "MEDIUM", "HIGH", "XHIGH"],
                    help="thinking level; default: the model's own default (3.8 Flash: MEDIUM, Gemini 4 Hydrogen: HIGH)")
    args = ap.parse_args()
    model = args.model
    names = [n.strip() for n in args.inputs.split(",") if n.strip()]
    unknown = [n for n in names if n not in CONFIG["inputs"]]
    if unknown:
        raise SystemExit(f"unknown input(s) {unknown}; known: {list(CONFIG['inputs'])}")

    draft = load_draft()
    note = None
    if args.note and not args.tag:
        raise SystemExit("--note needs --tag (a variant needs its own results folder)")
    if args.tag and not (args.note or args.thinking or args.model != CONFIG["model"]):
        raise SystemExit("--tag needs --note, --thinking or --model (otherwise it is the plain run)")
    if args.note:
        note = (HERE / args.note).read_text().strip()
        marker = "The original instructions follow."
        if draft.VIDEO_NOTE.count(marker) != 1:
            raise SystemExit("video note marker not found exactly once: stopped, nothing sent")
        draft.VIDEO_NOTE = draft.VIDEO_NOTE.replace(marker, note + "\n\n" + marker)
    if (model != CONFIG["model"] or args.thinking) and not args.tag:
        raise SystemExit("another model or thinking level needs its own --tag (and --note): stopped, nothing sent")
    run = args.split + (f"_{args.tag}" if args.tag else "")
    draft.contents = make_contents(draft)
    system, spec = draft.system_prompt()
    schema, families = draft.output_schema(spec), draft.garments()

    with (HERE / "inputs" / f"{args.split}_clips.csv").open() as f:
        clips = list(csv.DictReader(f))
    out_dir = HERE / "results" / run
    seconds_of = {r["clip_id"]: float(r["seconds"]) for r in clips}
    jobs, skipped = [], {}
    for name in names:
        spec_in = CONFIG["inputs"][name]
        done = load_done(out_dir / f"{name}.jsonl")
        todo = [r for r in clips if r["clip_id"] not in done][: args.limit]
        skipped[name] = len(done)
        for r in todo:
            cid = r["clip_id"]
            imgs = frames(frames_dir_name(name), cid) if spec_in["frames"] else []
            clip = {"type": r["video_type"], "keyframes": imgs, "video": HERE.parent / r["path"],
                    "seconds": float(r["seconds"])}
            if spec_in["frames"] and not imgs:
                p4_made = (HERE / "inputs" / "P4" / cid / "manifest.json").exists()
                if spec_in["frames"] == "pipeline" and p4_made:
                    clip = None
                elif spec_in["frames"] == "human":
                    print(f"{name}: {cid[:8]} has no human keyframes in any label file: not run (reported)")
                    continue
                else:
                    raise SystemExit(f"{name}: no frames for {cid}. Run 1_prepare_inputs.py"
                                     + (" and 2_pipeline_keyframes.py" if spec_in["frames"] == "pipeline" else ""))
            jobs.append((name, cid, clip, spec_in["source"]))
    print(f"split {args.split}: {len(clips)} clips; to do: " + ", ".join(
        f"{n} {sum(1 for j in jobs if j[0] == n)}" for n in names) + "; already done: "
        + ", ".join(f"{n} {s}" for n, s in skipped.items()))
    print(f"system prompt: {len(system):,} characters, sha256 {hashlib.sha256(system.encode()).hexdigest()[:12]}")
    estimate(jobs, model)
    if args.dry_run or not jobs:
        print("\ndry run: nothing sent." if args.dry_run else "\nnothing to do.")
        return

    if args.thinking:


        from google.genai import types
        level = getattr(types.ThinkingLevel, args.thinking)
        base_config = types.GenerateContentConfig

        class WithThinking(base_config):
            def __init__(self, **kw):
                kw.setdefault("thinking_config", types.ThinkingConfig(thinking_level=level))
                super().__init__(**kw)
        types.GenerateContentConfig = WithThinking
    pin, _, pout = CONFIG["prices"][model]["intro"]
    draft.PRICES[model] = (pin, pout)
    freeze(run, draft, system, model, note, args.thinking)
    lock = threading.Lock()
    ok = bad = 0
    cost = 0.0
    t0 = time.perf_counter()

    def one(job):
        name, cid, clip, source = job
        base = {"input": name, "clip_id": cid, "split": args.split, "variant": args.tag or "", "model": model,
                "thinking_level": args.thinking or "default"}
        if clip is None:
            return {**base, "status": "no_frames", "families": [], "items": [], "n_images": 0,
                    "seconds": seconds_of[cid],
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        rec = draft.ask(cid, clip, source, model, system, schema, families)
        rec.update(base, seconds=clip["seconds"], n_images=len(clip["keyframes"]) if source != "video" else 0,
                   frames=[q.name for q in clip["keyframes"]] if source != "video" else [])
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            good = rec["status"] in DONE
            ok, bad = ok + good, bad + (not good)
            cost += rec.get("cost_usd", 0) or 0
            with lock:
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / f"{rec['input']}.jsonl").open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{k}/{len(jobs)}] {rec['input']:4s} {rec['clip_id'][:8]} {rec['status']:9s} "
                  f"{len(rec.get('families') or []):2d} families  {rec.get('latency_s', 0):5.1f}s  "
                  f"${rec.get('cost_usd', 0) or 0:.4f}" + (f"  {rec.get('error', '')[:120]}" if not good else ""))
    wall = round(time.perf_counter() - t0, 1)
    log = {"split": args.split, "inputs": names, "calls": len(jobs), "ok": ok, "failed": bad, "wall_s": wall,
           "cost_usd_intro_no_cache_discount": round(cost, 4),
           "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "run_logs").mkdir(exist_ok=True)
    (out_dir / "run_logs" / f"tag_{datetime.datetime.now():%Y%m%dT%H%M%S}.json").write_text(json.dumps(log, indent=1))
    print(f"\n{ok} ok, {bad} failed, {wall}s, about ${cost:.2f} (intro price, before the cache discount)."
          + (" Re-run the same command to retry the failed ones." if bad else ""))


if __name__ == "__main__":
    main()
