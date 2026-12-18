import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

from common import HERE, clip_path, eval_clips, splits


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise SystemExit("no ffmpeg: run  $PY -m pip install imageio-ffmpeg  (the labelling notebook's ffmpeg)")


def make_clip(ffmpeg, url, out):
    web = ["-user_agent", "Mozilla/5.0"] if url.startswith("http") else []
    cmd = [ffmpeg, "-y", "-loglevel", "error", *web, "-i", url, "-t", "20",
           "-c", "copy", "-movflags", "+faststart", str(out)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        ok = r.returncode == 0
        err = r.stderr.strip()[-200:]
    except subprocess.TimeoutExpired:
        ok, err = False, "timeout after 180 s"
    if not ok:
        out.unlink(missing_ok=True)
    return ok and out.exists(), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--from", dest="sources", nargs="*", default=[], help="zip files or folders to search first")
    ap.add_argument("--download", action="store_true", help="cut missing clips from Inditex's URL")
    ap.add_argument("--verify", type=int, default=0, help="also re-cut N clips that are already here, into clips_verify/")
    args = ap.parse_args()
    out = HERE / "clips"
    out.mkdir(exist_ok=True)
    clips = eval_clips(args.split)
    need = {c for c in clips if clip_path(c) is None}
    print(f"{args.split}: {len(clips)} GT clips, {len(clips) - len(need)} already on disk, {len(need)} to get")
    for src in (Path(s).expanduser() for s in args.sources):
        if not need:
            break
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                names = {Path(n).name: n for n in z.namelist() if n.endswith(".mp4")}
                for c in sorted(need):
                    if f"{c}.mp4" in names:
                        with z.open(names[f"{c}.mp4"]) as fi, (out / f"{c}.mp4").open("wb") as fo:
                            shutil.copyfileobj(fi, fo)
        elif src.is_dir():
            for c in sorted(need):
                hit = next(src.rglob(f"{c}.mp4"), None)
                if hit:
                    shutil.copy2(hit, out / f"{c}.mp4")
        need = {c for c in need if clip_path(c) is None}
    sp = splits()
    if need and args.download:
        ffmpeg = ffmpeg_exe()
        for k, c in enumerate(sorted(need), 1):
            ok, err = make_clip(ffmpeg, sp[c]["url"], out / f"{c}.mp4")
            print(f"[{k}/{len(need)}] {c[:8]} {'ok' if ok else 'FAILED: ' + err}")
        need = {c for c in need if clip_path(c) is None}
    if args.verify:
        ffmpeg = ffmpeg_exe()
        vdir = HERE / "clips_verify"
        vdir.mkdir(exist_ok=True)
        have = [c for c in clips if clip_path(c) is not None and clip_path(c).parent != out][: args.verify]
        for c in have:
            ok, err = make_clip(ffmpeg, sp[c]["url"], vdir / f"{c}.mp4")
            print(f"verify {c[:8]}: {'re-cut ok' if ok else 'FAILED: ' + err}")
    print(f"still missing: {len(need)}" + (f" {sorted(need)}" if need else ""))


if __name__ == "__main__":
    main()
