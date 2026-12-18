"""Garment ground truth, step 1: an expensive model drafts the garments of every fashion clip with INDITEX'S
tagging prompt, then a person corrects the drafted families in correct_garments.ipynb (the corrected list is the
ground truth; the full per-item drafts, with attributes, are kept for a later attribute ground truth).

Prompt = Inditex's static-image tagging prompt (secrets/inditex_tagging_prompt.json, not in git), word for word,
with the taxonomy (secrets/itx_clothing_woman_taxonomy.csv) pasted into its 7 placeholders, plus a short preface:
  - the input is the first 20 s of one social-media video (not one image): one item seen at several moments is
    ONE item; the quality / prominence exclusions apply per moment, not to the whole video;
  - brand, magazine and creator videos are the content to tag, not advertisements to exclude (our assumption,
    to confirm with Henrique);
  - the video's fashion category (hand label) with Inditex's definition, as context only.

Input (--source): video (default; the 20 s clip, Gemini's default 1 fps), keyframes (the hand-picked frames of
labelling v2) or both (video + keyframes in the same call).

    python garment_gt/draft.py clips                                     # clips, per video type
    python garment_gt/draft.py run --clips test5 --source video          # 5 clips, real calls
    python garment_gt/draft.py run --clips test5 --source keyframes
    python garment_gt/draft.py run --clips test5 --source both
    python garment_gt/draft.py tokens                                    # where the input tokens go
    python garment_gt/draft.py compare --clips test5                     # garments found per source
    python garment_gt/draft.py versions                                  # prompt v1 vs v2 on the same clips
    python garment_gt/draft.py run --clips all                           # drafts for every clip (to correct)
    python garment_gt/draft.py export      # filled prompt + full requests + example answers, to send to Inditex

Vertex AI (Inditex project, gcloud login), same setup as pool_mining/cascade.py. Answers go to garment_gt/out/
(local, not in git); prompt + settings are frozen in garment_gt/experiments/<name>/frozen.json.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import datetime
import hashlib
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "garment_gt"
OUT = HERE / "out"
EXPERIMENTS = HERE / "experiments"
FRAMES = ROOT / "labelling" / "frames_v2"
CLIPS = ROOT / "labelling" / "clips"
LABEL_DIRS = [ROOT / "labelling" / "labels_v2", ROOT / "labelling_checker" / "labels_checked"]   # later wins
TAXONOMY_CSV = ROOT / "secrets" / "itx_clothing_woman_taxonomy.csv"
INDITEX_PROMPT = ROOT / "secrets" / "inditex_tagging_prompt.json"
NOT_WORN = {"HAIR", "HOME", "MAKE UP & SKINCARE", "PERFUMES & FRAGRANCES"}   # as in bench/taxonomy.py
TYPES = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "FASHION_COMMENTARY"]
PILOT_PER_TYPE = {"HAUL": 3, "SHOPPING_DISCOVERY": 4, "OUTFIT_STYLING": 4, "FASHION_COMMENTARY": 4}
TEST5_PER_TYPE = {"HAUL": 1, "SHOPPING_DISCOVERY": 1, "OUTFIT_STYLING": 1, "FASHION_COMMENTARY": 2}
PLACEHOLDER = "**--Insert taxonomy here--**"
API_VERSION = "v1beta1"
# USD per 1M tokens, global endpoint (bench/google_cloud_ai_pricing_2026-11-23.csv); thinking is billed as output
PRICES = {"gemini-3.1-pro-preview": (2.00, 12.00), "gemini-3.8-flash": (0.75, 3.75), "gemini-3.6-flash": (0.75, 3.75)}
DEFAULT_MODEL = "gemini-3.1-pro-preview"

# Inditex's category definitions (labelling guide v4, same text as bench/taxonomy.py)
DEFINITIONS = {
    "HAUL": ("What have I bought / received?",
             "Videos whose main focus is showing clothing, accessories, or other fashion products that the person "
             "has recently bought or received. They may show them, try them on, or comment on them. The key point "
             "is that the narrative revolves around products they have already acquired."),
    "SHOPPING_DISCOVERY": ("What can I find / buy?",
                           "Videos whose main focus is discovering or exploring fashion products that are available "
                           "to buy. They usually take place during the shopping process, whether in a physical "
                           "store, on a website, or in an app."),
    "OUTFIT_STYLING": ("What should I wear / how should I style it?",
                       "Videos whose main focus is showing, building, or inspiring looks and ways of wearing "
                       "garments. This includes OOTDs, fit checks, clothing-focused GRWMs, outfit inspiration, "
                       'transitions, and "how to style" videos.'),
    "FASHION_COMMENTARY": ("What do I think / know / observe about fashion?",
                           "Videos whose main value comes from talking about fashion: giving opinions, analyzing, "
                           "reacting, recommending, evaluating, explaining, or informing. This includes commentary "
                           "on looks and runway shows, reviews, trends, fashion news, and educational content. "
                           "Runway videos, even with no one commenting, are in this category."),
}

PROMPT_VERSION = "v2"   # v1: video rules only in the user message · v2: VIDEO_NOTE on top of the system prompt
# Our additions to Inditex's prompt live in text files, one per version (edit a copy for a new version):
#   prompts/video_note_<version>.txt  added BEFORE Inditex's system prompt (their text below it is unchanged)
#   prompts/preface_<version>.txt     the user message before the media ({what}, {category}, {question}, {definition})
#   prompts/notes_for_next_version.md rule ideas + example clips collected while correcting
PROMPTS = HERE / "prompts"
VIDEO_NOTE = (PROMPTS / f"video_note_{PROMPT_VERSION}.txt").read_text()
PREFACE = (PROMPTS / f"preface_{PROMPT_VERSION}.txt").read_text()
WHAT = {"video": "the first 20 seconds of one social-media video",
        "keyframes": "{n} still frame{s} taken from the first 20 seconds of one social-media video, in time order",
        "both": "the first 20 seconds of one social-media video, followed by {n} still frame{s} taken from the same "
                "video (in time order) to show some moments in more detail"}


# ---------------------------------------------------------------- taxonomy + prompt
def taxonomy():
    if not TAXONOMY_CSV.exists():
        raise SystemExit(f"{TAXONOMY_CSV} not found: copy itx_clothing_woman_taxonomy.csv into secrets/")
    with TAXONOMY_CSV.open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["FAMILY"] not in NOT_WORN]


def garments():
    return sorted({r["FAMILY"] for r in taxonomy()})


# Look-alike families that people (and models) often swap: the "grouped" score counts each group as one family,
# next to the strict score, so the report can show how much of the error is only a boundary question.
FAMILY_GROUPS = {
    "UPPER (TOPS/SHIRTS/T-SHIRTS)": {"TOPS", "SHIRTS", "T-SHIRTS"},
    "SHOES (all footwear)": {"SHOES", "SNEAKERS", "HEELS", "FLATS & LOAFERS", "SANDALS", "BOOTS & ANKLE BOOTS"},
    "BLAZERS/JACKETS": {"BLAZERS", "JACKETS"},
    "PANTS/JEANS": {"PANTS", "JEANS"},
}


def grouped(families):
    """Families with each look-alike group replaced by its group name."""
    out = set()
    for f in families:
        out.add(next((g for g, members in FAMILY_GROUPS.items() if f in members), f))
    return out


def system_prompt():
    """Inditex's system prompt with the 7 taxonomy placeholders filled, in the order they appear:
    1 families (Task 1) · 2 list_of_tags (per family) · 3-4 print · 5 style_look · 6-7 material."""
    if not INDITEX_PROMPT.exists():
        raise SystemExit(f"{INDITEX_PROMPT} not found: save Inditex's prompt file there")
    spec = json.loads(INDITEX_PROMPT.read_text())
    text = spec["messages"][0]["content_blocks"][0]["text"]
    rows = taxonomy()
    values = lambda kind: sorted({r["ATTRIBUTE"] for r in rows if r["TYPE_ATTRIBUTE"] == kind})
    tags = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["TYPE_ATTRIBUTE"] not in ("PRINT", "MATERIAL", "STYLE_LOOK"):
            tags[r["FAMILY"]][r["TYPE_ATTRIBUTE"]].append(r["ATTRIBUTE"])
    per_family = "\n".join(f"{fam}: " + "; ".join(f"{t}: {' | '.join(v)}" for t, v in sorted(by.items()))
                           for fam, by in sorted(tags.items()))
    fill = [", ".join(garments()),
            "\n(tags are written TYPE:VALUE, e.g. 'SLEEVES:LONG SLEEVE')\n" + per_family + "\n",
            ", ".join(values("PRINT")), ", ".join(values("PRINT")),
            ", ".join(values("STYLE_LOOK")),
            ", ".join(values("MATERIAL")), ", ".join(values("MATERIAL"))]
    assert text.count(PLACEHOLDER) == len(fill), f"expected {len(fill)} placeholders, found {text.count(PLACEHOLDER)}"
    for v in fill:
        text = text.replace(PLACEHOLDER, v, 1)
    return VIDEO_NOTE + text, spec


def output_schema(spec):
    return spec["output_format_schema"]["parameters"]


def user_text(clip, source):
    n = len(clip["keyframes"])
    q, d = DEFINITIONS[clip["type"]]
    return PREFACE.format(what=WHAT[source].format(n=n, s="" if n == 1 else "s"), category=clip["type"],
                          question=q, definition=d)


FINAL_TEXT = "Analyze and classify tags given the content in the previous message"     # Inditex's last message


# ---------------------------------------------------------------- clips
def frame_path(cid, frame_number):
    hits = sorted((FRAMES / cid).glob(f"frame_{frame_number:02d}_*.jpg"))
    return hits[0] if hits else None


def load_clips():
    """{clip_id: {"type", "keyframes": [paths], "labelers"}} for fashion clips with keyframes."""
    by = collections.defaultdict(dict)
    for root in LABEL_DIRS:
        for p in root.glob("*/*.json"):
            r = json.loads(p.read_text())
            by[r["clip_id"]][r["labeler"]] = r                     # reviewed label overrides the original
    clips = {}
    for cid, labels in by.items():
        types = collections.Counter(r["category"] for r in labels.values() if r["category"] != "NOT_FASHION")
        if not types:
            continue
        frames = sorted({k["frame_number"] for r in labels.values() for k in r.get("keyframes") or []})
        paths = [p for n in frames if (p := frame_path(cid, n))]
        if paths:
            clips[cid] = {"type": types.most_common(1)[0][0], "keyframes": paths, "labelers": sorted(labels)}
    return dict(sorted(clips.items()))


def pick(clips, which, seed=0):
    if which == "all":
        return list(clips)
    per_type = TEST5_PER_TYPE if which == "test5" else PILOT_PER_TYPE
    rng, out = random.Random(seed), []
    for t in TYPES:
        ids = [c for c, v in clips.items() if v["type"] == t]
        out += rng.sample(ids, min(PILOT_PER_TYPE[t], len(ids)))[: per_type[t]]   # test5 = first clips of the pilot
    return out


# ---------------------------------------------------------------- record of what is sent
def freeze(name, frozen):
    """Same idea as bench/run.py and pool_mining/mine_pool.py: first run writes experiments/<name>/frozen.json,
    later runs stop if the prompt or settings changed. The prompt text itself is Inditex's (not in git): only its
    sha256 and the preface are stored."""
    from importlib import metadata
    path = EXPERIMENTS / name / "frozen.json"
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise SystemExit(f"{path}: the prompt/settings changed. Use a new --name.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    path.write_text(json.dumps({
        "sha256": digest, "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": git, "versions": {"google-genai": metadata.version("google-genai")}, "frozen": frozen},
        indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- model call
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


def contents(cid, clip, source):
    from google.genai import types
    parts = [types.Part(text=user_text(clip, source))]
    if source in ("video", "both"):
        parts.append(types.Part(inline_data=types.Blob(data=(CLIPS / f"{cid}.mp4").read_bytes(), mime_type="video/mp4")))
    if source in ("keyframes", "both"):
        for p in clip["keyframes"]:
            parts += [types.Part(text=f"Frame at {p.stem.split('_t')[-1]}:"),
                      types.Part(inline_data=types.Blob(data=p.read_bytes(), mime_type="image/jpeg"))]
    parts.append(types.Part(text=FINAL_TEXT))
    return [types.Content(role="user", parts=parts)]


def by_modality(details):
    return {d.get("modality", "?"): d.get("token_count", 0) for d in details or []}


def ask(cid, clip, source, model, system, schema, families):
    from google.genai import types
    config = types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                         response_mime_type="application/json", response_json_schema=schema)
    rec = {"clip_id": cid, "source": source, "model": model, "type": clip["type"],
           "n_images": len(clip["keyframes"]) if source != "video" else 0,
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            resp = client().models.generate_content(model=model, contents=contents(cid, clip, source), config=config)
            break
        except Exception as e:                                   # 429 / 5xx / network: retry, then record
            if attempt == 3:
                return {**rec, "status": "api_error", "error": f"{type(e).__name__}: {e}"[:400]}
            time.sleep(2 ** attempt * 5)
    rec["latency_s"] = round(time.perf_counter() - t0, 2)
    cand = resp.candidates[0] if resp.candidates else None          # why an answer is empty (safety block, ...)
    fb = resp.prompt_feedback
    rec.update(finish_reason=str(cand.finish_reason) if cand and cand.finish_reason else None,
               block_reason=str(fb.block_reason) if fb and fb.block_reason else None,
               block_message=(fb.block_reason_message if fb else None))
    u = resp.usage_metadata.model_dump(mode="json", exclude_none=True) if resp.usage_metadata else {}
    tin = u.get("prompt_token_count", 0)
    tout = u.get("candidates_token_count", 0) + u.get("thoughts_token_count", 0)
    p_in, p_out = PRICES.get(model, (0, 0))
    rec.update(input_tokens=tin, input_by_modality=by_modality(u.get("prompt_tokens_details")),
               cached_tokens=u.get("cached_content_token_count", 0), output_tokens=u.get("candidates_token_count", 0),
               thinking_tokens=u.get("thoughts_token_count", 0),
               cost_usd=round((tin * p_in + tout * p_out) / 1e6, 6))
    try:
        items = json.loads(resp.text).get("list_of_items") or []
        ok = set(families)
        rec.update(status="ok", items=items,
                   families=sorted({i.get("family") for i in items if i.get("family") in ok}),
                   other_families=sorted({str(i.get("family")) for i in items if i.get("family") not in ok}))
    except Exception as e:
        rec.update(status="unusable", error=f"{type(e).__name__}: {e}"[:200], raw=(resp.text or "")[:1000])
    return rec


def out_path(source, model, version=PROMPT_VERSION):
    return OUT / f"drafts_{source}_{model}_{version}.jsonl"


def load_jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def answers(source, model, version=PROMPT_VERSION):
    """Last ok answer per clip."""
    return {r["clip_id"]: r for r in load_jsonl(out_path(source, model, version)) if r["status"] == "ok"}


# ---------------------------------------------------------------- commands
def cmd_clips(args):
    clips = load_clips()
    n = [len(v["keyframes"]) for v in clips.values()]
    print(f"{len(clips)} fashion clips with keyframes · {sum(n) / len(n):.1f} keyframes per clip (min {min(n)}, "
          f"max {max(n)})")
    print(dict(collections.Counter(v["type"] for v in clips.values())))
    for w in ("test5", "pilot"):
        print(f"{w}:", {t: sum(clips[c]["type"] == t for c in pick(clips, w, args.seed)) for t in TYPES})


def cmd_run(args):
    families, clips = garments(), load_clips()
    system, spec = system_prompt()
    schema = output_schema(spec)
    ids = pick(clips, args.clips, args.seed)
    if args.source in ("video", "both"):
        missing = [c for c in ids if not (CLIPS / f"{c}.mp4").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} clips missing in {CLIPS} (e.g. {missing[0]})")
    done = answers(args.source, args.model)
    todo = [c for c in ids if c not in done]
    print(f"{len(ids)} clips ({args.clips}) · {len(done)} already answered · {len(todo)} to ask · "
          f"{args.model} on {args.source} · prompt {PROMPT_VERSION}")
    if args.dry_run or not todo:
        return
    freeze(f"garments_{args.source}_{args.model}_{PROMPT_VERSION}", {
        "model": args.model, "api_version": API_VERSION, "endpoint": "Vertex AI, global", "temperature": 0.0,
        "source": args.source, "prompt_version": PROMPT_VERSION, "video_note": VIDEO_NOTE,
        "inditex_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "inditex_prompt_file": "secrets/inditex_tagging_prompt.json + secrets/itx_clothing_woman_taxonomy.csv "
                               f"(families minus {sorted(NOT_WORN)})",
        "preface": PREFACE, "what": WHAT[args.source], "final_text": FINAL_TEXT, "definitions": DEFINITIONS,
        "schema": schema,
        "input": {"video": "labelling/clips/<id>.mp4 (first 20 s), Gemini default fps and media resolution",
                  "keyframes": "labelling/frames_v2 (2 fps), union of every labeller's keyframes",
                  "both": "video + keyframes in one call"}[args.source]})
    OUT.mkdir(parents=True, exist_ok=True)
    spent, counts, t0 = 0.0, collections.Counter(), time.time()
    with out_path(args.source, args.model).open("a") as f, cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(ask, c, clips[c], args.source, args.model, system, schema, families) for c in todo]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = fut.result()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            counts[rec["status"]] += 1
            spent += rec.get("cost_usd", 0)
            print(f"\r{i}/{len(todo)} · {(time.time() - t0) / 60:.1f} min · ${spent:.3f} · {dict(counts)}", end="")
            if rec["status"] != "ok":
                print(f"\n  {rec['clip_id'][:8]} {rec['status']}: {rec.get('error', '')[:300]}")
    print(f"\ndone -> {out_path(args.source, args.model)}")


def cmd_tokens(args):
    """Where the input tokens go: the instructions (Inditex prompt + taxonomy) vs the video vs the frames."""
    from google.genai import types
    system, _ = system_prompt()
    n_system = client().models.count_tokens(model=args.model, contents=[system]).total_tokens
    print(f"Inditex system prompt with the taxonomy pasted in: {n_system:,} tokens (count_tokens, no generation)\n")
    head = (f"{'clip':9s} {'type':19s} {'source':9s} {'imgs':>4s} {'TEXT':>7s} {'VIDEO':>6s} {'AUDIO':>6s} "
            f"{'IMAGE':>6s} {'= input':>8s} {'output':>6s} {'think':>6s} {'$':>7s}")
    print(head)
    rows = collections.defaultdict(list)
    for source in ("video", "keyframes", "both"):
        for c, r in answers(source, args.model, args.prompt_version).items():
            m = r.get("input_by_modality", {})
            rows[source].append(r)
            print(f"{c[:8]:9s} {r['type'][:19]:19s} {source:9s} {r['n_images']:4d} {m.get('TEXT', 0):7,d} "
                  f"{m.get('VIDEO', 0):6,d} {m.get('AUDIO', 0):6,d} {m.get('IMAGE', 0):6,d} {r['input_tokens']:8,d} "
                  f"{r['output_tokens']:6,d} {r['thinking_tokens']:6,d} {r['cost_usd']:7.4f}")
    print("\nmean per clip:")
    for source, rs in rows.items():
        mean = lambda f: sum(f(r) for r in rs) / len(rs)
        imgs = mean(lambda r: r["n_images"])
        img_tok = mean(lambda r: r.get("input_by_modality", {}).get("IMAGE", 0))
        vid = mean(lambda r: r.get("input_by_modality", {}).get("VIDEO", 0))
        aud = mean(lambda r: r.get("input_by_modality", {}).get("AUDIO", 0))
        print(f"  {source:9s} ({len(rs)} clips): text {mean(lambda r: r.get('input_by_modality', {}).get('TEXT', 0)):,.0f}"
              f" · video {vid:,.0f} · audio {aud:,.0f} · images {img_tok:,.0f}"
              + (f" ({img_tok / imgs:,.0f} per image, {imgs:.1f} images)" if imgs else "")
              + f" · input {mean(lambda r: r['input_tokens']):,.0f} · output+thinking "
                f"{mean(lambda r: r['output_tokens'] + r['thinking_tokens']):,.0f} · ${mean(lambda r: r['cost_usd']):.4f}")


def cmd_compare(args):
    """Which families each source finds on the same clips (video vs keyframes vs both)."""
    clips = load_clips()
    ids = pick(clips, args.clips, args.seed)
    got = {s: answers(s, args.model, args.prompt_version) for s in ("video", "keyframes", "both")}
    print(f"{'clip':9s} {'type':19s} source     families")
    tot = collections.Counter()
    for c in ids:
        have = {s: set(d[c]["families"]) for s, d in got.items() if c in d}
        if not have:
            continue
        allf = set().union(*have.values())
        for s, f in have.items():
            tot[f"{s}_found"] += len(f)
            tot[f"{s}_of_union"] += len(allf)
            missing = sorted(allf - f)
            print(f"{c[:8]:9s} {clips[c]['type'][:19]:19s} {s:10s} {', '.join(sorted(f)) or '-'}"
                  + (f"   [missing vs others: {', '.join(missing)}]" if missing else ""))
        print()
    for s in got:
        if tot[f"{s}_of_union"]:
            print(f"{s:10s}: finds {tot[f'{s}_found']} of {tot[f'{s}_of_union']} families found by any source "
                  f"({tot[f'{s}_found'] / tot[f'{s}_of_union']:.0%})")


REVIEW_NOTES = """# Our use of the Inditex tagging prompt on video: for review

Files:
- `system_prompt_filled.txt`: your system prompt, word for word, with the taxonomy pasted into the 7
  `**--Insert taxonomy here--**` placeholders (how we filled them: below). The only change to your text: one
  paragraph added ON TOP, the "VIDEO INPUT" note below.
- `request_<source>.json`: the full request we send, in the same layout as your file
  (`prompt_wout_taxonomy_and_images.txt`): system message, our user message (preface, then the video and/or the
  frames, then your closing line), model settings and your output schema (unchanged). Media are shown as
  placeholders; `video` = the clip only, `keyframes` = hand-picked frames only, `both` = video + frames.
- `example_answer_<source>.json`: one real answer of {model} for one clip, in your output format.

## How we filled the 7 placeholders (from `itx_clothing_woman_taxonomy.csv`)

| # | Where in your prompt | What we put there |
|---|---|---|
| 1 | Task 1, "controlled vocabulary" | the {n_fam} FAMILY values (we left out {not_worn}) |
| 2 | `list_of_tags` ALLOWED_VALUES | one line per family: every TYPE_ATTRIBUTE except PRINT, MATERIAL, STYLE_LOOK, written `TYPE: value \\| value` |
| 3, 4 | `print` | the {n_print} PRINT values, each once (not repeated per family) |
| 5 | `style_look` | the {n_style} STYLE_LOOK values, each once |
| 6, 7 | `material` | the {n_mat} MATERIAL values, each once |

## Questions for Inditex

1. Is this how your pipeline fills the placeholders? If possible, could you share the prompt exactly as it is sent
   (taxonomy filled in), or the code that fills it?
2. Tag format: we ask for `TYPE:VALUE` (e.g. `SLEEVES:LONG SLEEVE`) as in your examples. One example uses
   `DRESS LENGTH:MINI`, while the taxonomy file says `LENGTH`: which names should the model use?
3. Print, material and style values: listed once for all families, or per family (as in the CSV)?
4. Some values in your examples (e.g. `monochrome/solid`) are not in our taxonomy file: is there a newer version?
5. Videos: your prompt is for single images (it says "image" or "photo" about 40 times). We add the note below on
   top of it, and the user message gives the video's fashion category as context. In particular we tell the model
   NOT to treat brand / campaign / runway videos as advertisements to exclude (your rule excludes advertising
   images). Is that the right reading for video?

## The paragraph we add on top of your prompt

```
{video_note}```
"""


def cmd_export(args):
    """Write the filled prompt + full requests + example answers to a folder to share with Inditex."""
    system, spec = system_prompt()
    clips = load_clips()
    rows = taxonomy()
    out = OUT / "inditex_prompt_review"
    out.mkdir(parents=True, exist_ok=True)
    (out / "system_prompt_filled.txt").write_text(system)
    example_id = args.clip or pick(clips, "test5")[0]
    clip = clips[example_id]
    for source in ("video", "keyframes", "both"):
        user = [{"type": "text", "text": user_text(clip, source)}]
        if source in ("video", "both"):
            user.append({"type": "video", "data_source": "inline mp4",
                         "data": "**--first 20 s of the video, sent as an mp4 (Gemini samples 1 frame per second "
                                 "and also hears the audio)--**"})
        if source in ("keyframes", "both"):
            for p in clip["keyframes"]:
                user += [{"type": "text", "text": f"Frame at {p.stem.split('_t')[-1]}:"},
                         {"type": "image", "data_source": "inline jpeg", "data": "**--one hand-picked frame--**"}]
        user.append({"type": "text", "text": FINAL_TEXT})
        request = {"messages": [{"type": "system", "content_blocks": [{"type": "text", "text": system}]},
                                {"type": "human", "content_blocks": user}],
                   "llm_config": {"model_name": args.model, "temperature": 0.0},
                   "output_format_schema": spec["output_format_schema"],
                   "example_clip": {"clip_id": example_id, "fashion_category": clip["type"]}}
        (out / f"request_{source}.json").write_text(json.dumps(request, indent=1, ensure_ascii=False))
        ans = answers(source, args.model).get(example_id)
        if ans:
            (out / f"example_answer_{source}.json").write_text(json.dumps(
                {"clip_id": example_id, "fashion_category": clip["type"], "model": args.model, "input": source,
                 "list_of_items": ans["items"]}, indent=1, ensure_ascii=False))
    kinds = lambda k: len({r["ATTRIBUTE"] for r in rows if r["TYPE_ATTRIBUTE"] == k})
    (out / "README.md").write_text(REVIEW_NOTES.format(
        model=args.model, n_fam=len(garments()), not_worn=", ".join(sorted(NOT_WORN)),
        n_print=kinds("PRINT"), n_style=kinds("STYLE_LOOK"), n_mat=kinds("MATERIAL"), video_note=VIDEO_NOTE))
    print(f"-> {out}")
    for p in sorted(out.iterdir()):
        print(f"   {p.name:32s} {p.stat().st_size / 1000:7.1f} kB")


def cmd_versions(args):
    """Same clips, same input, two prompt versions: what changed (families, item count, tokens)."""
    a, b = args.old, args.new
    for source in ("video", "keyframes", "both"):
        old, new = answers(source, args.model, a), answers(source, args.model, b)
        both = sorted(set(old) & set(new))
        if not both:
            continue
        print(f"\n== {source}: {a} -> {b} ({len(both)} clips)")
        same = 0
        for c in both:
            fo, fn = set(old[c]["families"]), set(new[c]["families"])
            same += fo == fn
            print(f"  {c[:8]} {old[c]['type'][:19]:19s} items {len(old[c]['items'])}->{len(new[c]['items'])} · "
                  f"input {old[c]['input_tokens']:,}->{new[c]['input_tokens']:,} · "
                  + ("same families" if fo == fn else
                     f"only {a}: {', '.join(sorted(fo - fn)) or '-'} | only {b}: {', '.join(sorted(fn - fo)) or '-'}"))
        cost = lambda d: sum(d[c]["cost_usd"] for c in both)
        print(f"  same family list in {same}/{len(both)} clips · cost {a} ${cost(old):.3f}, {b} ${cost(new):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--prompt-version", default=PROMPT_VERSION, help="which saved answers to read")
    sub.add_parser("clips", parents=[common], help="count the clips")
    r = sub.add_parser("run", parents=[common], help="ask the model for draft garments")
    r.add_argument("--clips", choices=("test5", "pilot", "all"), default="test5")
    r.add_argument("--source", choices=("video", "keyframes", "both"), default="video")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--dry-run", action="store_true", help="count only")
    sub.add_parser("tokens", parents=[common], help="input tokens per modality of the answers so far")
    c = sub.add_parser("compare", parents=[common], help="families found per source")
    c.add_argument("--clips", choices=("test5", "pilot", "all"), default="test5")
    v = sub.add_parser("versions", parents=[common], help="compare two prompt versions on the same clips")
    v.add_argument("--old", default="v1")
    v.add_argument("--new", default=PROMPT_VERSION)
    e = sub.add_parser("export", parents=[common], help="filled prompt + requests + example answers, to share")
    e.add_argument("--clip", help="clip_id used for the example request/answer (default: first test5 clip)")
    args = ap.parse_args()
    {"clips": cmd_clips, "run": cmd_run, "tokens": cmd_tokens, "compare": cmd_compare,
     "export": cmd_export, "versions": cmd_versions}[args.cmd](args)


if __name__ == "__main__":
    main()
