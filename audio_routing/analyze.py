"""Audio groups per labelled category: no audio / music only / speech + music / speech only / other.

    python audio_routing/analyze.py
    python audio_routing/analyze.py --labels labelling/labels_v2            # original team labels
    python audio_routing/analyze.py --transcripts audio_routing/out/transcripts_small.jsonl
    python audio_routing/analyze.py --show music_only --category OUTFIT_STYLING   # list clips of one cell

Speech needs BOTH: AST hears speech in >= --speech-frac of the windows, and Whisper keeps
>= --min-words words after its hallucination filter (so sung lyrics count as music, not speech).
"""
import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATS = ["NOT_FASHION", "FASHION_COMMENTARY", "OUTFIT_STYLING", "SHOPPING_DISCOVERY", "HAUL"]
GROUPS = ["no_audio", "music_only", "speech_music", "speech_only", "other"]
RUNWAY = re.compile(r"runway|catwalk|red carpet|photo ?shoot|campaign|fashion (show|week)", re.I)


def load_labels(folder):
    """Main labels only (one per clip); shared clips are counted with their main labeller."""
    out = {}
    for p in folder.glob("*/*.json"):
        lab = json.loads(p.read_text())
        if lab.get("role") == "main" and lab.get("status") == "done":
            out[lab["clip_id"]] = lab
    return out


def load_jsonl(path):
    return {r["clip_id"]: r for r in map(json.loads, path.open())} if path.exists() else {}


def frac(xs, t):
    return sum(x >= t for x in xs) / len(xs) if xs else 0.0


def audio_group(t, e, score=0.4, speech_frac=0.2, music_frac=0.3, min_words=5):
    """One clip's group from its Whisper record t and AST record e."""
    if not t["has_audio"] or t.get("silent"):
        return "no_audio"
    speech = frac(e["speech"], score) >= speech_frac and (t.get("n_words") or 0) >= min_words
    music = frac(e["music"], score) >= music_frac
    return {(True, True): "speech_music", (True, False): "speech_only",
            (False, True): "music_only", (False, False): "other"}[(speech, music)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=ROOT / "labelling_checker" / "labels_checked", type=Path)
    ap.add_argument("--transcripts", default=ROOT / "audio_routing" / "out" / "transcripts_large-v3-turbo.jsonl",
                    type=Path)
    ap.add_argument("--events", default=ROOT / "audio_routing" / "out" / "audio_events.jsonl", type=Path)
    ap.add_argument("--score", type=float, default=0.4, help="AST window score that counts as speech / music")
    ap.add_argument("--speech-frac", type=float, default=0.2, help="share of windows with speech")
    ap.add_argument("--music-frac", type=float, default=0.3, help="share of windows with music")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--show", choices=GROUPS, help="list the clips of one group")
    ap.add_argument("--category", help="with --show: only this category")
    args = ap.parse_args()

    labels, tr, ev = load_labels(args.labels), load_jsonl(args.transcripts), load_jsonl(args.events)
    print(f"{len(labels)} labelled clips · {sum(c in tr for c in labels)} transcripts · "
          f"{sum(c in ev for c in labels)} AST records")

    def group(cid):
        return audio_group(tr[cid], ev[cid], args.score, args.speech_frac, args.music_frac, args.min_words)

    rows = collections.defaultdict(collections.Counter)
    clips_by = collections.defaultdict(list)
    for cid, lab in labels.items():
        if cid not in tr or cid not in ev:
            continue
        g = group(cid)
        text = " ".join(lab.get(k) or "" for k in ("notes", "difficult_reason", "check_note"))
        keys = [lab["category"], "ALL"]
        if lab["category"] != "NOT_FASHION":
            keys.append("FASHION (all 4)")
            if RUNWAY.search(text):
                keys.append("runway/photoshoot*")
        for k in keys:
            rows[k][g] += 1
            rows[k]["n"] += 1
        clips_by[(g, lab["category"])].append((cid, tr[cid].get("text", "")))

    print(f"\nwindow score >= {args.score}: speech in >= {args.speech_frac:.0%} of windows (and >= "
          f"{args.min_words} Whisper words), music in >= {args.music_frac:.0%}\n")
    print(f"{'category':20s} {'clips':>5s}" + "".join(f"{g:>16s}" for g in GROUPS))
    for k in CATS + ["FASHION (all 4)", "runway/photoshoot*", "ALL"]:
        c = rows.get(k)
        if c:
            print(f"{k:20s} {c['n']:5d}" + "".join(f"{c[g]:7d} ({c[g] / c['n']:4.0%})  " for g in GROUPS))
    print("\n* fashion clips whose notes mention runway, red carpet, photoshoot, campaign or fashion show/week")

    if args.show:
        print(f"\n--- {args.show}" + (f" · {args.category}" if args.category else ""))
        for (g, cat), items in sorted(clips_by.items()):
            if g == args.show and (not args.category or cat == args.category):
                for cid, text in items:
                    print(f"{cat:20s} {cid}  {text[:100]}")


if __name__ == "__main__":
    main()
