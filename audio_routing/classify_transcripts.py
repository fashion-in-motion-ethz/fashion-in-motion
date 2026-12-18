"""Category from the transcript alone, with Gemini on Vertex AI (Inditex project, gcloud login, no API key).

Only the transcript TEXT is sent (no video, no audio). Picks clips with speech (audio group
speech_music or speech_only), by default only useful ones (category != NOT_FASHION), spread over the
categories. Saves the answer and the token counts per call, then prints accuracy and token totals.

    python audio_routing/classify_transcripts.py --n 10
    python audio_routing/classify_transcripts.py --n 0 --all-categories      # every clip with speech
"""
import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import CATS, ROOT, audio_group, load_jsonl, load_labels  # noqa: E402

PROMPT = """You classify short Instagram fashion videos by their MAIN INTENT, using only what is said in the video
(an automatic speech transcript, possibly in another language, possibly with errors). You do not see the video.

Categories:
- HAUL: what have I bought / received? (haul, unboxing, PR haul, try-on haul)
- SHOPPING_DISCOVERY: what can I find / buy? (come shopping with me, new in store, store walkthrough, new arrivals)
- OUTFIT_STYLING: what should I wear / how to style it? (outfit of the day, fit check, get ready with me about clothes, ways to style an item)
- FASHION_COMMENTARY: what do I think / know about fashion? (comments on looks, runway shows, celebrity looks, trends, reviews, fashion news, interviews about fashion)
- NOT_FASHION: fashion is not really the subject (storytime, dance, comedy, travel, podcasts, lifestyle)
- CANNOT_TELL: the transcript is not enough to decide.

Transcript:
\"\"\"{text}\"\"\"
"""

SCHEMA = types.Schema(type="OBJECT", required=["summary", "category", "confidence", "reason"],
                      property_ordering=["summary", "category", "confidence", "reason"], properties={
    "summary": types.Schema(type="STRING", description="what the speech is about, in English, 1-2 sentences"),
    "category": types.Schema(type="STRING", enum=CATS + ["CANNOT_TELL"]),
    "confidence": types.Schema(type="NUMBER", description="0 to 1"),
    "reason": types.Schema(type="STRING", description="why this category and not a close one, one sentence"),
})


def pick(labels, tr, ev, n, all_categories, seed):
    """Clips with speech, spread over the categories (round robin), reproducible."""
    by_cat = collections.defaultdict(list)
    for cid, lab in sorted(labels.items()):
        if cid in tr and cid in ev and audio_group(tr[cid], ev[cid]) in ("speech_music", "speech_only"):
            if all_categories or lab["category"] != "NOT_FASHION":
                by_cat[lab["category"]].append(cid)
    rng = random.Random(seed)
    for v in by_cat.values():
        rng.shuffle(v)
    chosen, cats = [], [c for c in CATS if by_cat[c]]
    while cats and (n == 0 or len(chosen) < n):
        for c in list(cats):
            if by_cat[c] and (n == 0 or len(chosen) < n):
                chosen.append(by_cat[c].pop())
            if not by_cat[c]:
                cats.remove(c)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="number of clips (0 = all with speech)")
    ap.add_argument("--all-categories", action="store_true", help="also NOT_FASHION clips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default=ROOT / "labelling_checker" / "labels_checked", type=Path)
    ap.add_argument("--transcripts", default=ROOT / "audio_routing" / "out" / "transcripts_large-v3-turbo.jsonl",
                    type=Path)
    ap.add_argument("--events", default=ROOT / "audio_routing" / "out" / "audio_events.jsonl", type=Path)
    ap.add_argument("--out", default=ROOT / "audio_routing" / "out" / "transcript_categories.jsonl", type=Path)
    ap.add_argument("--project", default="itx-ethcolab-dev")
    ap.add_argument("--location", default="global")
    ap.add_argument("--model", default="gemini-3.8-flash")
    args = ap.parse_args()

    labels, tr, ev = load_labels(args.labels), load_jsonl(args.transcripts), load_jsonl(args.events)
    done = load_jsonl(args.out)
    clips = [c for c in pick(labels, tr, ev, args.n, args.all_categories, args.seed) if c not in done]
    print(f"{len(clips)} clips to classify with {args.model} ({len(done)} already in {args.out.name})")

    client = genai.Client(vertexai=True, project=args.project, location=args.location)
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                         response_schema=SCHEMA)
    with args.out.open("a") as f:
        for i, cid in enumerate(clips, 1):
            t0 = time.time()
            r = client.models.generate_content(model=args.model, contents=PROMPT.format(text=tr[cid]["text"]),
                                               config=config)
            u = r.usage_metadata
            rec = {"clip_id": cid, "model": args.model, "label": labels[cid]["category"],
                   "audio_group": audio_group(tr[cid], ev[cid]), "language": tr[cid].get("language"),
                   **json.loads(r.text), "seconds": round(time.time() - t0, 2),
                   "input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
                   "thinking_tokens": getattr(u, "thoughts_token_count", None) or 0}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i:3d}. {cid[:8]}  label {rec['label']:20s} gemini {rec['category']:20s} "
                  f"({rec['confidence']:.2f})  {rec['reason'][:70]}")

    rows = list(load_jsonl(args.out).values())
    ok = sum(r["category"] == r["label"] for r in rows)
    fashion_ok = sum((r["category"] == "NOT_FASHION") == (r["label"] == "NOT_FASHION")
                     for r in rows if r["category"] != "CANNOT_TELL")
    n_tell = sum(r["category"] != "CANNOT_TELL" for r in rows)
    print(f"\n{len(rows)} clips · exact category {ok}/{len(rows)} · CANNOT_TELL "
          f"{len(rows) - n_tell} · fashion vs not (when it decided) {fashion_ok}/{n_tell}")
    print("\nper label: right / CANNOT_TELL / total")
    for c in CATS:
        m = [r for r in rows if r["label"] == c]
        if m:
            print(f"  {c:20s} {sum(r['category'] == c for r in m):3d} / "
                  f"{sum(r['category'] == 'CANNOT_TELL' for r in m):3d} / {len(m):3d}")
    conf = collections.Counter((r["label"], r["category"]) for r in rows if r["label"] != r["category"])
    print("most common mix-ups (label -> gemini):", conf.most_common(6))
    tok = {k: sum(r[k] for r in rows) for k in ("input_tokens", "output_tokens", "thinking_tokens")}
    print(f"tokens: {tok} · per clip: " + ", ".join(f"{k} {v / len(rows):.0f}" for k, v in tok.items())
          + f" · mean call time {sum(r['seconds'] for r in rows) / len(rows):.1f}s")


if __name__ == "__main__":
    main()
