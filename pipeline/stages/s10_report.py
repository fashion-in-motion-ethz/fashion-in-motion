"""Stage 10 - an HTML report to inspect and demo a run (open report.html in a browser).

Shows: the frame funnel (decoded -> sampled -> usable -> with protagonist -> sent to tagger),
the scene timeline, each scene's protagonist and keyframes with what they add, coverage per
body region, and how the selection strategies compare at the same budget.

In:  frames.json, scenes.json, keyframes.json  (+ everything else, optional)
Out: report.html + report/*.jpg
"""
import html
import json

import cv2

from ..common import SKELETON, frames_by_scene
from ..selection import UNITS

NAME = "report"
REQUIRES = ["frames.json", "scenes.json", "keyframes.json"]
OPTIONAL = ["quality.json", "detections.json", "tracks.json", "protagonists.json",
            "visibility.json", "manifest.json", "tags.json", "run_log.json"]
PRODUCES = ["report.html"]

STATUS_COLOR = {"ok": "#2f9e62", "ambiguous": "#d08a1c", "crowd": "#c2552f",
                "no_person": "#8a8f98", "no_stable_person": "#8a8f98"}


def _annotate(run, fr, dets, assign, track, out_name, width=420):
    img = cv2.imread(str(run.path(fr["path"])))
    h, w = img.shape[:2]
    people = (dets or {}).get(str(fr["i"])) or []
    ids = (assign or {}).get(str(fr["i"])) or [None] * len(people)
    for p, tid in zip(people, ids):
        x1, y1, x2, y2 = int(p["box"][0] * w), int(p["box"][1] * h), int(p["box"][2] * w), int(p["box"][3] * h)
        main = tid == track
        col = (60, 200, 90) if main else (150, 150, 150)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if main else 1)
        if main and p["kps"]:
            pts = [(int(k[0] * w), int(k[1] * h), k[2]) for k in p["kps"]]
            for a, b in SKELETON:
                if pts[a][2] > 0.5 and pts[b][2] > 0.5:
                    cv2.line(img, pts[a][:2], pts[b][:2], (40, 220, 255), 2)
            for x, y, cf in pts:
                if cf > 0.5:
                    cv2.circle(img, (x, y), 3, (0, 140, 255), -1)
    s = width / w
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    p = run.path("report") / out_name
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f"report/{out_name}"


def _thumb(run, fr, out_name, width=160):
    img = cv2.imread(str(run.path(fr["path"])))
    s = width / img.shape[1]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(run.path("report") / out_name), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return f"report/{out_name}"


def _opt(run, name):
    return run.read(name) if run.exists(name) else None


def run(run, cfg):
    fj = run.read("frames.json")
    frames = fj["frames"]
    fmap = {fr["i"]: fr for fr in frames}
    scenes = run.read("scenes.json")["scenes"]
    kf = run.read("keyframes.json")
    quality = (_opt(run, "quality.json") or {}).get("frames", {})
    dets = (_opt(run, "detections.json") or {}).get("frames")
    assign = (_opt(run, "tracks.json") or {}).get("assign")
    prot = {s["scene"]: s for s in (_opt(run, "protagonists.json") or {}).get("scenes", [])}
    vis = (_opt(run, "visibility.json") or {}).get("records", [])
    manifest = _opt(run, "manifest.json")
    stage_log = (_opt(run, "run_log.json") or {}).get("stages", {})
    run.path("report").mkdir(exist_ok=True)
    by_scene = frames_by_scene(frames, scenes)
    vis_idx = {(r["track"], r["i"]): r for r in vis}

    # ---- funnel
    usable = sum(1 for v in quality.values() if v["usable"]) if quality else len(frames)
    with_prot = len({r["i"] for r in vis})
    picked = sum(len(it["picks"]) for it in kf["items"])
    funnel = [("Frames in video", fj["video"]["n_frames"]),
              (f"Sampled at {fj['effective_fps']} fps", len(frames)),
              ("Pass quality filter", usable),
              ("Show a protagonist", with_prot),
              ("Sent to tagger", picked)]
    fmax = max(1, funnel[0][1])

    E = html.escape
    parts = []
    parts.append(f"<h1>{E(fj['video']['path'].split('/')[-1])}</h1>")
    parts.append(f"<p class=sub>{fj['video']['width']}×{fj['video']['height']} · "
                 f"{fj['video']['duration']:.1f} s · {len(scenes)} scenes · strategy "
                 f"<b>{E(kf['strategy'])}</b>, budget {kf['budget']} frames per protagonist per scene</p>")

    # funnel
    parts.append("<h2>Frame funnel</h2><div class=funnel>")
    for label, n in funnel:
        pct = 100 * n / fmax
        parts.append(f"<div class=frow><span class=fl>{E(label)}</span>"
                     f"<span class=fbar><i style='width:{max(pct, 0.4):.2f}%'></i></span>"
                     f"<span class=fn>{n:,}</span></div>")
    parts.append(f"</div><p class=note>The tagger sees {picked} of {fj['video']['n_frames']:,} frames "
                 f"({100 * picked / max(1, fj['video']['n_frames']):.2f}%).</p>")

    # timeline
    dur = max(1e-6, fj["video"]["duration"])
    parts.append("<h2>Scenes</h2><div class=timeline>")
    for s in scenes:
        st = prot.get(s["id"], {}).get("status", "ok")
        w = 100 * (s["end_t"] - s["start_t"]) / dur
        parts.append(f"<a href='#scene{s['id']}' class=seg style='width:{w:.3f}%;background:{STATUS_COLOR.get(st, '#888')}' "
                     f"title='Scene {s['id']}: {s['start_t']:.1f}-{s['end_t']:.1f}s, {st}'>{s['id'] if w > 3 else ''}</a>")
    parts.append("</div><div class=legend>" + "".join(
        f"<span><i style='background:{c}'></i>{k.replace('_', ' ')}</span>" for k, c in STATUS_COLOR.items()
        if k != "no_stable_person") + "</div>")

    # comparison
    comp = kf.get("comparison", {})
    if comp:
        parts.append("<h2>Selection strategies, same budget</h2>"
                     "<table class=cmp><tr><th>Strategy</th><th>Frames picked</th><th>Mean coverage</th><th></th></tr>")
        for s, v in comp.items():
            mc = v["mean_coverage"]
            bar = f"<span class=cbar><i style='width:{100 * (mc or 0):.1f}%'></i></span>"
            cls = " class=cur" if s == kf["strategy"] else ""
            parts.append(f"<tr{cls}><td>{E(s)}</td><td>{v['frames']}</td>"
                         f"<td>{'' if mc is None else f'{mc:.2f}'}</td><td>{bar}</td></tr>")
        parts.append("</table><p class=note>Coverage = share of the garment evidence visible anywhere in the scene "
                     "(body region × view, weighted by size, sharpness, occlusion) that the picked frames contain. "
                     "It is a proxy computed from the same pose signals the coverage strategy optimises, so it "
                     "favours that strategy; confirm with human labels or the tagger.</p>")

    # per scene
    items_by_scene = {}
    for it in kf["items"]:
        items_by_scene.setdefault(it["scene"], []).append(it)
    tags_by = {(t["scene"], t["track"], t["frame_idx"]): t["tags"]
               for t in (_opt(run, "tags.json") or {}).get("items", [])}
    man_by = {}
    for m in (manifest or {}).get("items", []):
        man_by[(m["scene"], m["track"], m["frame_idx"])] = m

    parts.append("<h2>Scene by scene</h2>")
    for s in scenes:
        sid = s["id"]
        pr = prot.get(sid, {})
        st = pr.get("status", "?")
        sf = by_scene[sid]
        n_ok = sum(1 for fr in sf if quality.get(str(fr["i"]), {}).get("usable", True))
        parts.append(f"<section id=scene{sid}><h3><span class=dot style='background:{STATUS_COLOR.get(st, '#888')}'></span>"
                     f"Scene {sid} <small>{s['start_t']:.1f}–{s['end_t']:.1f} s · {len(sf)} sampled · "
                     f"{n_ok} usable · {pr.get('max_people', 0)} people max · {E(st.replace('_', ' '))}</small></h3>")
        if pr.get("candidates"):
            cs = ", ".join(f"#{c['track']} ({c['score']:.2f}, in {c['presence'] * 100:.0f}%)" for c in pr["candidates"][:4])
            parts.append(f"<p class=cands>Candidates by prominence: {E(cs)}</p>")
        its = items_by_scene.get(sid, [])
        if not its:
            strip = "".join("<img src='%s'>" % _thumb(run, fr, "th_%d.jpg" % fr["i"], 120)
                            for fr in sf[:: max(1, len(sf) // 6)][:6])
            parts.append(f"<p class=note>No protagonist, nothing sent to the tagger.</p><div class=strip>{strip}</div></section>")
            continue
        for it in its:
            tr = it["track"]
            parts.append(f"<h4>Protagonist #{tr} · seen in {it['n_candidates']} of {it['n_scene_frames']} frames · "
                         f"coverage {it['coverage']['ratio'] if it['coverage']['ratio'] is not None else '–'}</h4><div class=picks>")
            for pk in it["picks"]:
                fr = fmap[pk["i"]]
                src = _annotate(run, fr, dets, assign, tr, f"kf_{sid}_{tr}_{pk['i']}.jpg")
                r = vis_idx.get((tr, pk["i"]))
                meta = ""
                if r:
                    meta = (f"{r['view']} · h {r['size']:.2f} · sharp {r['crop_sharpness']:.0f}"
                            + (f" · occl {r['occlusion']:.2f}" if r["occlusion"] > 0.05 else "")
                            + (f" · cut {'/'.join(r['truncated'])}" if r["truncated"] else ""))
                m = man_by.get((sid, tr, fr["frame_idx"]))
                crops = ""
                if m:
                    crops = "".join(f"<img class=crop src='{m['images'][k]}' title='{k}'>"
                                    for k in ("person", "top", "bottom") if k in m["images"])
                tg = tags_by.get((sid, tr, fr["frame_idx"]), {})
                tag_html = "".join(
                    f"<div class=meta><b>{E(reg)}</b>: " + E(", ".join(f"{a} {v[0]} ({v[1]:.2f})" for a, v in at.items() if v[0])) + "</div>"
                    for reg, at in tg.items())
                parts.append(f"<figure><img src='{src}'><figcaption><b>{fr['t']:.1f}s</b> {E(pk['why'])}"
                             f"<br><span class=meta>{E(meta)}</span></figcaption>"
                             f"<div class=crops>{crops}</div>{tag_html}</figure>")
            parts.append("</div>")
            # coverage bars
            cov = it["coverage"]
            rows = "".join(
                f"<tr><td>{u.replace('_', ' ')}</td><td><span class=cov><i class=av style='width:{100 * cov['available'][u]:.0f}%'></i>"
                f"<i class=ac style='width:{100 * cov['achieved'][u]:.0f}%'></i></span></td>"
                f"<td>{cov['achieved'][u]:.2f} / {cov['available'][u]:.2f}</td></tr>" for u in UNITS)
            alt = it.get("compare", {})
            alt_rows = ""
            for s_name, v in alt.items():
                cv_txt = "" if v["coverage"] is None else "%.2f" % v["coverage"]
                times = ", ".join("%.1fs" % fmap[i]["t"] for i in v["frames"])
                alt_rows += (f"<tr><td>{E(s_name)}</td><td>{len(v['frames'])}</td><td>{cv_txt}</td>"
                             f"<td class=ts>{times}</td></tr>")
            parts.append(f"<div class=two><div><h5>Coverage by region (picked vs best in scene)</h5>"
                         f"<table class=covt>{rows}</table></div>"
                         f"<div><h5>Other strategies here</h5><table class=cmp><tr><th>Strategy</th><th>Frames</th>"
                         f"<th>Coverage</th><th>Times</th></tr>{alt_rows}</table></div></div>")
        parts.append("</section>")

    if stage_log:
        parts.append("<h2>Stages</h2><table class=cmp><tr><th>Stage</th><th>Status</th><th>Seconds</th><th>Result</th></tr>")
        for k, v in stage_log.items():
            secs = f"{v['seconds']:.1f}" if "seconds" in v else ""
            parts.append(f"<tr><td>{E(k)}</td><td>{E(v['status'])}</td><td>{secs}</td>"
                         f"<td class=ts>{E(json.dumps(v.get('summary', {})))}</td></tr>")
        parts.append("</table>")

    page = TEMPLATE.replace("{{BODY}}", "\n".join(parts)).replace("{{TITLE}}", E(fj["video"]["path"].split("/")[-1]))
    run.path("report.html").write_text(page)
    return {"report": "report.html"}


TEMPLATE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Run report · {{TITLE}}</title>
<style>
:root{--bg:#fbfaf8;--fg:#1d1f23;--mut:#6b7079;--line:#e4e1dc;--card:#fff;--acc:#2f6fb0;--acc2:#b9d3ee}
@media (prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e8e6e3;--mut:#9aa0a8;--line:#2c3036;--card:#1e2125;--acc:#6aa7e0;--acc2:#2c4a68}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 12px;border-bottom:1px solid var(--line);padding-bottom:6px}
h3{font-size:16px;margin:0 0 6px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}h3 small{color:var(--mut);font-weight:400}h4{font-size:14px;margin:14px 0 8px}h5{font-size:13px;margin:6px 0;color:var(--mut);font-weight:600}
.sub,.note,.cands{color:var(--mut)}.note{font-size:13px;max-width:820px}
.funnel{display:grid;gap:6px;max-width:820px}.frow{display:grid;grid-template-columns:190px 1fr 70px;gap:10px;align-items:center}
.fbar{height:16px;background:var(--line);border-radius:3px;overflow:hidden}.fbar i{display:block;height:100%;background:var(--acc)}.fn{text-align:right;font-variant-numeric:tabular-nums}
.timeline{display:flex;height:30px;border-radius:4px;overflow:hidden;gap:2px}.seg{color:#fff;font-size:12px;display:flex;align-items:center;justify-content:center;text-decoration:none;min-width:3px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--mut);margin-top:6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
table{border-collapse:collapse;font-size:13px}td,th{padding:4px 10px 4px 0;text-align:left;vertical-align:middle}th{color:var(--mut);font-weight:600}
.cmp tr.cur td{font-weight:600}.cbar,.cov{display:inline-block;width:160px;height:10px;background:var(--line);border-radius:3px;position:relative;overflow:hidden}
.cbar i{position:absolute;left:0;top:0;bottom:0;background:var(--acc)}.cov i{position:absolute;left:0;top:0;bottom:0}.cov .av{background:var(--acc2)}.cov .ac{background:var(--acc)}
.ts{color:var(--mut);font-size:12px}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;margin:14px 0}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.picks{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
figure{margin:0}figure>img{width:100%;border-radius:4px;display:block}figcaption{font-size:13px;margin-top:4px}.meta{color:var(--mut);font-size:12px}
.crops{display:flex;gap:6px;margin-top:6px;align-items:flex-end}.crop{height:90px;border-radius:3px;border:1px solid var(--line)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:12px}.strip{display:flex;gap:6px;flex-wrap:wrap}.strip img{border-radius:3px}
@media (max-width:760px){.two{grid-template-columns:1fr}.frow{grid-template-columns:120px 1fr 56px}}
</style></head><body><main>{{BODY}}</main></body></html>"""
