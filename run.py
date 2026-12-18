#!/usr/bin/env python3
"""Run the pipeline, or any part of it, on one video.

  python run.py video.mp4                          # all stages -> runs/<video>/
  python run.py video.mp4 --from select            # rerun selection onwards (reuses earlier outputs)
  python run.py video.mp4 --only select report     # just these stages
  python run.py video.mp4 --from select --set select.strategy=gate --out runs/gate
  python run.py --list                             # show stages and their file contracts
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from pipeline.common import Run, load_config
from pipeline.stages import BY_NAME, ORDER


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", help="run directory (default runs/<video name>)")
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--only", nargs="+", metavar="STAGE")
    g.add_argument("--from", dest="start", metavar="STAGE")
    ap.add_argument("--to", dest="stop", metavar="STAGE")
    ap.add_argument("--reuse-from", metavar="RUN_DIR",
                    help="copy earlier stage outputs from another run dir (e.g. to try a new strategy in a new folder)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for m in ORDER:
            print(f"{m.NAME:12s} needs {', '.join(m.REQUIRES):55s} -> {', '.join(m.PRODUCES)}"
                  + (f"   (uses if present: {', '.join(m.OPTIONAL)})" if getattr(m, 'OPTIONAL', None) else ""))
        return
    if not a.video:
        ap.error("video is required")

    video = Path(a.video).resolve()
    run = Run(a.out or Path("runs") / video.stem)
    cfg = load_config(a.config, a.set)

    if a.reuse_from:
        src = Path(a.reuse_from)
        for p in src.iterdir():
            dst = run.dir / p.name
            if not dst.exists():
                (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst)

    if not run.exists("run.json") or run.meta.get("video") != str(video):
        run.write("run.json", {"video": str(video)})
    run.write("config.used.json", cfg)

    names = [m.NAME for m in ORDER]
    if a.only:
        bad = [s for s in a.only if s not in BY_NAME]
        if bad:
            ap.error(f"unknown stage(s) {bad}; choose from {names}")
        todo = [BY_NAME[s] for s in a.only]
    else:
        i0 = names.index(a.start) if a.start else 0
        i1 = names.index(a.stop) + 1 if a.stop else len(names)
        todo = ORDER[i0:i1]

    steps = cfg.get("steps", names)
    bad = [s for s in steps if s not in BY_NAME]
    if bad:
        ap.error(f"unknown stage(s) {bad} in config 'steps'; choose from {names}")
    producer = {f: m.NAME for m in ORDER for f in m.PRODUCES}

    # run_log.json: per stage, whether it ran / was removed / stopped, and how long it took.
    # Stages not selected this time (--only/--from) keep their entry from the earlier run.
    log = run.read("run_log.json") if run.exists("run_log.json") else {}
    log["steps"] = steps
    stages = log.setdefault("stages", {})
    for m in todo:
        if m.NAME not in steps:
            # removed: delete its old outputs so no later stage reads a file from an earlier run
            for f in m.PRODUCES:
                run.path(f).unlink(missing_ok=True)
            if hasattr(m, "default"):
                m.default(run, cfg)
                stages[m.NAME] = {"status": "removed, default used"}
            else:
                stages[m.NAME] = {"status": "removed"}
            print(f"[{m.NAME}] {stages[m.NAME]['status']}")
            run.write("run_log.json", log)
            continue
        missing = [f for f in m.REQUIRES if not run.exists(f)]
        if missing:
            why = ", ".join(f"{f} (from '{producer.get(f, 'run.py')}')" for f in missing)
            # this stage and the ones after it did not run: drop their old outputs and log entries
            rest = todo[todo.index(m):]
            for later in rest:
                for f in later.PRODUCES:
                    run.path(f).unlink(missing_ok=True)
                stages[later.NAME] = {"status": "not reached", "reason": f"'{m.NAME}' stopped"}
            stages[m.NAME] = {"status": "stopped", "reason": f"missing {why}"}
            run.write("run_log.json", log)
            sys.exit(f"[{m.NAME}] stopped: missing {why}. Add that stage to 'steps' or run it first.")
        t0 = time.time()
        print(f"[{m.NAME}] ...", end=" ", flush=True)
        summary = m.run(run, cfg) or {}
        dt = time.time() - t0
        print(f"{dt:.1f}s {json.dumps(summary)}")
        stages[m.NAME] = {"status": "ran", "seconds": round(dt, 2), "summary": summary}
        run.write("run_log.json", log)
    print(f"done -> {run.dir}" + (f"  (open {run.path('report.html')})" if run.exists("report.html") else ""))


if __name__ == "__main__":
    main()
