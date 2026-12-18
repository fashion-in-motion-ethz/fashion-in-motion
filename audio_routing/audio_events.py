"""Speech / music scores per 2 s window with AST (Audio Spectrogram Transformer, AudioSet labels). Free, local.

One JSON line per clip with the per-window scores; analyze.py turns them into
no audio / music only / speech + music / speech only / other.

    python audio_routing/audio_events.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from faster_whisper import decode_audio
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ROOT = Path(__file__).resolve().parent.parent
SR = 16000
MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SPEECH = ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
          "Conversation", "Narration, monologue"]
MUSIC = ["Music"]
SINGING = ["Singing"]   # sung lyrics: Whisper transcribes them, but they are music, not speech


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", default=ROOT / "labelling" / "clips", type=Path)
    ap.add_argument("--seconds", type=float, default=None, help="only use the first N seconds of audio")
    ap.add_argument("--out", type=Path, default=None, help="default: out/audio_events[_<N>s].jsonl")
    ap.add_argument("--window-s", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.out is None:
        suffix = f"_{args.seconds:g}s" if args.seconds else ""
        args.out = ROOT / "audio_routing" / "out" / f"audio_events{suffix}.jsonl"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["clip_id"] for line in args.out.open()} if args.out.exists() else set()
    clips = sorted(p for p in args.clips_dir.glob("*.mp4") if p.stem not in done)
    print(f"{len(clips)} clips to process ({len(done)} already done)")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL).to(device).eval()
    ids = model.config.label2id
    groups = {name: [ids[l] for l in labels] for name, labels in
              (("speech", SPEECH), ("music", MUSIC), ("singing", SINGING))}

    win = int(args.window_s * SR)
    t0 = time.time()
    with args.out.open("a") as f:
        for i, path in enumerate(clips, 1):
            rec = {"clip_id": path.stem, "model": MODEL, "window_s": args.window_s}
            try:
                audio = decode_audio(str(path), sampling_rate=SR)
            except Exception:          # no audio stream
                audio = np.zeros(0, dtype=np.float32)
            if args.seconds:
                audio = audio[: int(args.seconds * SR)]
            rec["seconds"] = args.seconds
            chunks = [audio[k:k + win] for k in range(0, len(audio), win) if len(audio[k:k + win]) >= SR // 2]
            scores = {g: [] for g in groups}
            for b in range(0, len(chunks), args.batch):
                x = fe(chunks[b:b + args.batch], sampling_rate=SR, return_tensors="pt").to(device)
                with torch.no_grad():
                    p = torch.sigmoid(model(**x).logits).cpu().numpy()
                for g, idx in groups.items():
                    scores[g] += [round(float(v), 3) for v in p[:, idx].max(axis=1)]
            rec["n_windows"] = len(chunks)
            rec.update(scores)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"\r{i}/{len(clips)}  {time.time() - t0:.0f}s", end="")
    print("\ndone ->", args.out)


if __name__ == "__main__":
    main()
