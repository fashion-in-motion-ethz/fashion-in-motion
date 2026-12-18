"""Test 2: does sampling at 2 fps lose people, compared with looking at every frame?

  python simple/test_sampling.py examples/video2_crop.mp4

Runs the person detector on EVERY frame of the video. The 2-fps sample is the subset
the simple pipeline would look at. Then compares, second by second, whether a person
was found, and how long the detector took in each case.
"""
import sys
import time

import cv2
from ultralytics import YOLO

from simple_pipeline import FPS, MIN_CONF, MODEL


def detect_every_frame(model, video):
    """Return [(time in s, people found, detector seconds)] for every frame, and the video fps."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows, idx = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t0 = time.time()
        n = len(model.predict(img, conf=MIN_CONF, classes=[0], verbose=False)[0].boxes)
        rows.append((idx / fps, n, time.time() - t0))
        idx += 1
    cap.release()
    return rows, fps


def main(video):
    model = YOLO(str(MODEL))
    every, fps = detect_every_frame(model, video)
    step = max(1, round(fps / FPS))
    sampled = every[::step]                  # exactly the frames the simple pipeline keeps

    n_seconds = int(every[-1][0]) + 1
    with_person = lambda rows: {int(t) for t, n, _ in rows if n > 0}
    full, samp = with_person(every), with_person(sampled)
    agree = sum((s in full) == (s in samp) for s in range(n_seconds))
    missed = sorted(full - samp)

    print(f"\n{'':28s}{'every frame':>14s}{'2 fps sample':>14s}")
    print(f"{'frames analysed':28s}{len(every):>14d}{len(sampled):>14d}")
    print(f"{'detector time (s)':28s}{sum(r[2] for r in every):>14.1f}{sum(r[2] for r in sampled):>14.1f}")
    print(f"{'seconds with a person':28s}{len(full):>14d}{len(samp):>14d}   (of {n_seconds})")
    print(f"\n{len(every) / len(sampled):.0f}x fewer frames; same answer in {agree} of {n_seconds} seconds "
          f"({100 * agree / n_seconds:.0f}%)")
    print("seconds where the sample missed a person:", missed or "none")


if __name__ == "__main__":
    main(sys.argv[1])
