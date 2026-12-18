"""One self-contained HTML page for a demo: a few runs (crops + tags + timings), the evaluation vs the human labels,
and the known weak spots. Images are embedded, so the file can be sent as is.

  python eval/demo_report.py 31a22cab 6fd5d412 b8d3a085        # video id prefixes (runs/<id>/ must be a full run)
  open runs/demo_report.html
"""
import base64
import glob
import html
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
E = html.escape
SHOW = ["garment_type", "colour", "pattern", "sleeve_length", "fit", "length", "material"]


def data_uri(path, height=220):
    img = cv2.imread(str(path))
    s = height / img.shape[0]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def usernames():
    out = {}
    for f in glob.glob(str(ROOT / "labelling/labelling_data/labels/*/*.json")):
        d = json.load(open(f))
        out[d["video_id"]] = d.get("username", "")
    return out


def video_section(rd, names):
    vid = rd.name
    log = json.load(open(rd / "run_log.json"))["stages"]
    man = json.load(open(rd / "manifest.json"))
    kf = json.load(open(rd / "keyframes.json"))
    fj = json.load(open(rd / "frames.json"))
    tags = {(t["scene"], t["track"], t["frame_idx"]): t["tags"] for t in json.load(open(rd / "tags.json"))["items"]}
    total = sum(v.get("seconds", 0) for v in log.values() if v["status"] == "ran")
    n_total, n_samp = fj["video"]["n_frames"], len(fj["frames"])
    people = {}                                   # (scene, track) -> manifest items
    for it in man["items"]:
        people.setdefault((it["scene"], it["track"]), []).append(it)
    seen = {(i["scene"], i["track"]): (i["n_candidates"], i["n_scene_frames"]) for i in kf["items"]}
    head = (f"{fj['video']['duration']:.0f} s video, {n_total} frames &rarr; {n_samp} sampled &rarr; "
            f"<b>{len(man['items'])} kept</b> &rarr; <b>{len(people)} {'person' if len(people) == 1 else 'people'} tagged</b> "
            f"in {total:.0f} s")
    out = []
    for k, ((sc, tr), its) in enumerate(sorted(people.items()), 1):
        nc, ns = seen.get((sc, tr), (0, 0))
        rows = []
        for it in sorted(its, key=lambda x: x["t"]):
            cells = []
            for region in ("person", "top", "bottom"):
                pth = it["images"].get(region)
                if not pth:
                    continue
                t = tags.get((it["scene"], it["track"], it["frame_idx"]), {}).get(region, {})
                lines = "".join(f"<tr><td>{E(a.replace('_', ' '))}</td><td style='opacity:{0.4 + 0.6 * v[1]:.2f}'>{E(str(v[0]))}</td><td class=cf>{v[1]:.2f}</td></tr>"
                                for a, v in t.items() if a in SHOW and v[0])
                cells.append(f"<figure><img src='{data_uri(rd / pth)}'><figcaption>{region}</figcaption>"
                             f"<table class=tags>{lines}</table></figure>")
            rows.append(f"<div class=frame><h4>at {it['t']:.1f} s</h4><div class=crops>{''.join(cells)}</div></div>")
        out.append(f"<h4 class=person>Person {k} <small>on screen in {nc} of {ns} sampled frames</small></h4>{''.join(rows)}")
    stage_t = "".join(f"<tr><td>{E(k)}</td><td>{v['seconds']:.1f} s</td></tr>" for k, v in log.items() if v["status"] == "ran")
    cmp_t = "".join(f"<tr><td>{E(s_)}</td><td>{v['frames']}</td><td>{v['mean_coverage'] if v['mean_coverage'] is not None else '-'}</td></tr>"
                    for s_, v in kf.get("comparison", {}).items())
    tech = (f"<details><summary>How the frames were chosen, and timings</summary>"
            f"<p class=meta>Frame selection strategies at the same budget (coverage = share of the visible garment evidence kept):</p>"
            f"<table><tr><th>strategy</th><th>frames</th><th>coverage</th></tr>{cmp_t}</table>"
            f"<p class=meta>Time per stage:</p><table><tr><th>stage</th><th>seconds</th></tr>{stage_t}</table>"
            f"<p class=meta><a href='{vid}/report.html'>Full pipeline report</a> (needs the runs folder next to this file)</p></details>")
    return (f"<section><h3>@{E(names.get(vid, '?'))} <small>{vid[:8]}</small></h3><p class=head>{head}</p>"
            f"{''.join(out)}{tech}</section>")


def eval_section():
    f = ROOT / "eval/results.json"
    if not f.exists():
        return ""
    res = json.load(open(f))["results"]
    keys = ["useful", "n_protagonists", "visible:upper_body", "visible:arms", "visible:lower_body", "visible:feet",
            "seen:upper_body_front", "seen:upper_body_back", "seen:lower_body_front", "seen:lower_body_back"]
    cols = [c for c in res if c.startswith("pipeline vs")]
    head = "".join(f"<th>{E(c.replace('pipeline vs ', 'vs '))}</th>" for c in cols)
    body = "".join("<tr><td>" + E(k.replace("_", " ").replace(":", ": ")) + "</td>"
                   + "".join(f"<td>{E(res[c].get(k, '-'))}</td>" for c in cols) + "</tr>" for k in keys)
    return f"<table><tr><th>Pipeline agreement with human labels</th>{head}</tr>{body}</table>"


def main():
    ids = sys.argv[1:]
    names = usernames()
    secs = []
    for i in ids:
        m = glob.glob(str(ROOT / "runs" / f"{i}*" / "tags.json"))
        if m:
            secs.append(video_section(Path(m[0]).parent, names))
        else:
            print(f"no full run (with tags.json) for {i}, skipped")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Garment tagging pipeline demo</title><style>
:root{{--bg:#fff;--fg:#1b1d21;--mut:#6b7280;--line:#e3e5e8;--card:#f6f7f9;--acc:#2f6fed}}
@media(prefers-color-scheme:dark){{:root{{--bg:#14161a;--fg:#e8e9ec;--mut:#9aa0aa;--line:#2a2e35;--card:#1c1f25;--acc:#7aa2ff}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:980px;margin:0 auto;padding:24px 16px 60px}}h1{{font-size:26px;margin:0 0 4px}}h2{{margin:36px 0 8px;font-size:20px}}
h3{{margin:28px 0 2px}}h4{{margin:14px 0 6px;font-size:14px;color:var(--mut);font-weight:600}}small{{color:var(--mut);font-weight:400}}
.meta,.lead{{color:var(--mut)}}.flow{{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}}
.flow span{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:3px 9px;font-size:13px}}
.flow .new{{border-color:var(--acc);color:var(--acc)}}
.crops{{display:flex;gap:12px;flex-wrap:wrap}}figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;min-width:150px}}
figure img{{height:220px;display:block;border-radius:4px}}figcaption{{font-size:12px;color:var(--mut);margin:4px 0}}
ul{{list-style:none;padding:0;margin:0;font-size:13px}}li span{{color:var(--mut)}}li i{{font-style:normal;font-size:11px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}th{{color:var(--mut);font-weight:600}}
.person{{font-size:16px;color:var(--fg);margin:20px 0 4px}}.head{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px}}table.tags{{margin-top:2px}}table.tags td{{border:0;padding:1px 6px 1px 0;font-size:13px}}table.tags td:first-child,table.tags td.cf{{color:var(--mut)}}table.tags td.cf{{font-size:11px;text-align:right}}details{{margin-top:14px}}summary{{cursor:pointer;color:var(--acc)}}.warn li{{margin:4px 0}}.warn{{padding-left:18px}}
</style></head><body><main>
<h1>Video garment tagging: pipeline demo</h1>
<p class=lead>Video in, the best frames of the main person out, and garment tags for each crop.</p>
<div class=flow><span>sample</span><span>scenes</span><span>quality</span><span>detect (pose)</span><span>track</span><span>protagonist</span>
<span>visibility</span><span>select frames</span><span>crop</span><span class=new>tag (Gemini)</span><span>report</span></div>
<h2>Examples</h2><p class=meta>Per person: the frames the pipeline chose and the three crops the tagger sees (whole person, top, bottom). The small number is Gemini's own confidence (0 to 1); lower values are faded. It is the model's self-reported score, not a measured accuracy.</p>
{''.join(secs)}
<h2>How well does it work?</h2>
<p class=meta>Compared with 53 videos labelled by hand (Chris and Juan Carlos, 28 each, 3 in common). Video level: the pipeline's people are not matched to the labelled people one by one.</p>
{eval_section()}
<h2>Known weak spots</h2><ul class=warn>
<li>The "useful" rule is too loose: it ignores person size and sharpness, so far-away or blurry people count.</li>
<li>Feet and lower body are reported visible more often than people see them.</li>
<li>People who change outfit, and groups or runways, can be under-covered by the frame selection.</li>
<li>Tag values are free text from Gemini (e.g. "navy blue" vs "dark blue"); no fixed vocabulary or merging across crops yet.</li>
<li>Tags are not scored: there is no ground truth for garment attributes yet.</li></ul>
<h2>Next</h2><ul class=warn><li>Use the Inditex tagger (same interface) and its attribute vocabulary.</li>
<li>Tighten "useful"; merge tags per garment and per outfit; test smaller detection images for speed.</li></ul>
</main></body></html>"""
    out = ROOT / "runs" / "demo_report.html"
    out.write_text(page)
    print(f"{out}  ({out.stat().st_size // 1024} KB, {len(secs)} videos)")


if __name__ == "__main__":
    main()
