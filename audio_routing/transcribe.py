"""Probe and transcribe the audio of the labelled clips, locally (faster-whisper, nothing leaves the laptop).

One JSON line per clip: audio stream present?, loudness, detected language, transcript.
Segments that look like hallucinations are dropped (see is_hallucination); the raw text is kept too.
Re-running skips clips already in the output file.

    python audio_routing/transcribe.py                          # large-v3-turbo, full 20 s
    python audio_routing/transcribe.py --model small
    python audio_routing/transcribe.py --seconds 5              # only the first 5 s
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from faster_whisper import WhisperModel, decode_audio

ROOT = Path(__file__).resolve().parent.parent
SR = 16000

# Hallucination filter (Whisper's own defaults + a repetition check)
MAX_NO_SPEECH = 0.6       # with LOW_LOGPROB: Whisper's "this segment is not speech" rule
LOW_LOGPROB = -1.0
MAX_COMPRESSION = 2.4     # very repetitive text ("Ik heb het niet... Ik heb het niet...")
MIN_LANGUAGE_PROB = 0.5   # below this the whole clip is treated as unreliable


def audio_stream(path, ffmpeg):
    """Codec name of the first audio stream, or None."""
    err = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Stream #.*Audio: (\w+)", err)
    return m.group(1) if m else None


def is_hallucination(s):
    return (s.avg_logprob < LOW_LOGPROB and s.no_speech_prob > MAX_NO_SPEECH) or s.compression_ratio > MAX_COMPRESSION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", default=ROOT / "labelling" / "clips", type=Path)
    ap.add_argument("--model", default="large-v3-turbo", help="tiny | base | small | medium | large-v3 | large-v3-turbo")
    ap.add_argument("--seconds", type=float, default=None, help="only use the first N seconds of audio")
    ap.add_argument("--out", type=Path, default=None, help="default: out/transcripts_<model>[_<N>s].jsonl")
    ap.add_argument("--silence-dbfs", type=float, default=-50.0, help="RMS below this = silent track")
    args = ap.parse_args()
    if args.out is None:
        suffix = f"_{args.seconds:g}s" if args.seconds else ""
        args.out = ROOT / "audio_routing" / "out" / f"transcripts_{args.model}{suffix}.jsonl"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(line)["clip_id"] for line in args.out.open()}
    clips = sorted(p for p in args.clips_dir.glob("*.mp4") if p.stem not in done)
    print(f"{len(clips)} clips to process ({len(done)} already in {args.out.name})")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    t0 = time.time()
    with args.out.open("a") as f:
        for i, path in enumerate(clips, 1):
            rec = {"clip_id": path.stem, "model": args.model, "seconds": args.seconds,
                   "audio_codec": audio_stream(path, ffmpeg)}
            rec["has_audio"] = rec["audio_codec"] is not None
            if rec["has_audio"]:
                audio = decode_audio(str(path), sampling_rate=SR)
                if args.seconds:
                    audio = audio[: int(args.seconds * SR)]
                rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
                rec["audio_s"] = round(audio.size / SR, 2)
                rec["rms_dbfs"] = round(float(20 * np.log10(rms)), 1) if rms > 0 else None
                rec["silent"] = bool(rms == 0 or rec["rms_dbfs"] < args.silence_dbfs)
                if not rec["silent"]:
                    segs, info = model.transcribe(audio, vad_filter=True, beam_size=5)
                    segs = list(segs)
                    lang_ok = info.language_probability >= MIN_LANGUAGE_PROB
                    kept = [s for s in segs if lang_ok and not is_hallucination(s)]
                    rec.update({
                        "language": info.language, "language_prob": round(info.language_probability, 3),
                        "language_ok": lang_ok,
                        # after the hallucination filter
                        "speech_s": round(sum(s.end - s.start for s in kept), 2),
                        "n_words": sum(len(s.text.split()) for s in kept),
                        "text": " ".join(s.text.strip() for s in kept),
                        # before the filter, for checking
                        "raw_speech_s": round(sum(s.end - s.start for s in segs), 2),
                        "raw_n_words": sum(len(s.text.split()) for s in segs),
                        "raw_text": " ".join(s.text.strip() for s in segs),
                        "n_dropped": len(segs) - len(kept),
                        "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                                      "avg_logprob": round(s.avg_logprob, 3),
                                      "no_speech_prob": round(s.no_speech_prob, 3),
                                      "compression_ratio": round(s.compression_ratio, 2),
                                      "kept": s in kept} for s in segs],
                    })
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"\r{i}/{len(clips)}  {time.time() - t0:.0f}s", end="")
    print("\ndone ->", args.out)


if __name__ == "__main__":
    main()
