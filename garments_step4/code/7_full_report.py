import csv
import html
import importlib.util
import json
import re

from common import CONFIG, HERE, price

spec = importlib.util.spec_from_file_location("rep", HERE / "5_report.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)

OUT = HERE / "out"
NAMES = {"V": "whole video", "V2": "whole video, repeat", "U4": "4 even frames", "U8": "8 even frames",
         "P4": "YOLO keyframes", "VP4": "video + YOLO keyframes", "H": "human keyframes"}


def rows(split, name):
    q = OUT / split / name
    return list(csv.DictReader(q.open())) if q.exists() else []


def md_section(split, title_start):
    text = (OUT / split / "scores.md").read_text().splitlines()
    out, on = [], False
    for line in text:
        if line.startswith("## "):
            on = line.startswith("## " + title_start)
            continue
        if on:
            out.append(line)
    return out


def md_to_html(lines):
    res, table, in_list = [], [], False

    def flush():
        if table:
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in table if not re.match(r"^\|[-| ]+\|$", r)]
            res.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cells[0]) + "</tr>" + "".join(
                "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[1:]) + "</table>")
            table.clear()
    for line in lines:
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(line))
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("- "):
            if not in_list:
                res.append("<ul>")
                in_list = True
            res.append(f"<li>{line[2:]}</li>")
            continue
        if in_list:
            res.append("</ul>")
            in_list = False
        if line.strip():
            res.append(f"<p>{line}</p>")
    flush()
    if in_list:
        res.append("</ul>")
    return "\n".join(res)


def runs_table():
    trs = []
    for split in ("dev", "test"):
        for name in CONFIG["inputs"]:
            q = HERE / "results" / split / f"{name}.jsonl"
            if not q.exists():
                continue
            recs = [json.loads(line) for line in q.read_text().splitlines()]
            last = {}
            for r in recs:
                if r["clip_id"] not in last or r["status"] in ("ok", "no_frames"):
                    last[r["clip_id"]] = r
            ok = sum(r["status"] == "ok" for r in last.values())
            nof = sum(r["status"] == "no_frames" for r in last.values())
            blocked = sum(bool(r.get("block_reason")) for r in last.values() if r["status"] not in ("ok", "no_frames"))
            cost = sum(price(CONFIG["model"], r, "intro") for r in recs if r["status"] == "ok")
            trs.append(f"<tr><td>{split}</td><td><b>{name}</b></td><td>{NAMES.get(name, '')}</td><td>{len(last)}</td>"
                       f"<td>{ok}</td><td>{nof}</td><td>{blocked}</td><td>${cost:.2f}</td></tr>")
    return ("<table><tr><th>split</th><th>input</th><th>what the model sees</th><th>clips</th><th>answered</th>"
            "<th>no call (YOLO found no person)</th><th>blocked by Google's filter</th><th>billed (intro)</th></tr>"
            + "".join(trs) + "</table>")


def score_table(rs):
    cols = [("candidate", "candidate"), ("clips", "clips"), ("taxonomy_f1", "Taxonomy F1"), ("f1_lo", "lo"),
            ("f1_hi", "hi"), ("precision", "precision"), ("recall", "recall"), ("grouped_f1", "grouped F1"),
            ("recall_clothing", "recall clothing"), ("recall_footwear", "recall shoes"),
            ("recall_accessories", "recall accessories"), ("families_per_video", "families/video"),
            ("gt_families_per_video", "GT families/video"), ("usd_per_10s_nocache", "USD/10 s no cache"),
            ("usd_per_10s_intro", "USD/10 s billed"), ("api_s_per_10s", "API s/10 s")]
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for _, h in cols) + "<th>what</th></tr>"]
    for r in rs:
        cls = ' class="new"' if r["group"] == "new" else ' class="ref"' if r["group"] == "reference" else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(r.get(k, '')))}</td>" for k, _ in cols)
                   + f"<td class='what'>{html.escape(r['what'])}</td></tr>")
    return "".join(out) + "</table>"


def by_type_table(split):
    br = rows(split, "by_video_type.csv")
    if not br:
        return ""
    groups = list(dict.fromkeys(r["clips_group"] for r in br))
    cands = list(dict.fromkeys(r["candidate"] for r in br))
    out = ["<table><tr><th>candidate</th>" + "".join(f"<th>{g}</th>" for g in groups) + "</tr>"]
    for c in cands:
        cells = []
        for g in groups:
            h = next((r for r in br if r["clips_group"] == g and r["candidate"] == c), None)
            cells.append(f"{h['taxonomy_f1']} [{float(h['f1_lo']):.2f}-{float(h['f1_hi']):.2f}], {h['clips']} clips" if h else "")
        out.append(f"<tr><td><b>{c}</b></td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    return "".join(out) + "</table>"


def paired_list(split):
    pr = rows(split, "paired_vs_V.csv")
    return "<ul>" + "".join(f"<li><b>{p['candidate']}</b> minus V: {float(p['mean_f1_diff']):+.3f} "
                            f"[{float(p['lo']):+.3f}, {float(p['hi']):+.3f}], {p['clips']} clips: <b>{p['clear']}</b></li>"
                            for p in pr) + "</ul>"


def answer_box():
    t = {r["candidate"]: r for r in rows("test", "scores.csv")}
    s = {r["alias"]: r for r in rows("test", "STRATEGIES_garments.csv")}
    pairs = {p["candidate"]: p for p in rows("test", "paired_vs_V.csv")}
    rec = (OUT / "test" / "shortlist.txt").read_text().split()[0]
    r = t[rec]
    others = "".join(
        f"<li><b>{c}</b> ({NAMES.get(c, '')}): {t[c]['taxonomy_f1']} [{float(t[c]['f1_lo']):.2f}-{float(t[c]['f1_hi']):.2f}], "
        f"{float(t[c]['usd_per_10s_nocache']) * 360:.2f} USD per hour; against V {float(pairs[c]['mean_f1_diff']):+.3f} "
        f"[{float(pairs[c]['lo']):+.3f}, {float(pairs[c]['hi']):+.3f}]: <b>{pairs[c]['clear']}</b></li>"
        for c in t if c not in (rec, "PRO") and t[c]["group"] == "new" and c in pairs)
    same = {x["candidate"]: x for x in rows("dev", "scores_same_clips.csv")}
    dg = (f"<li>Decisions API garments (Chris's DG, dev, {same['DG']['clips']} clips): {same['DG']['taxonomy_f1']} against "
          f"{same['V']['taxonomy_f1']} for the whole video on the same clips.</li>") if "DG" in same and "V" in same else ""
    cost = md_section("test", "Where the money goes")
    shares = [re.findall(r"(\d+)%", ln) for ln in cost if ln.startswith("| ") and "%" in ln]
    p_lo, p_hi = min(int(x[0]) for x in shares), max(int(x[0]) for x in shares)
    o_lo, o_hi = min(int(x[1]) for x in shares), max(int(x[1]) for x in shares)
    return f"""<div class="answer"><h2>Answer</h2>
<p><b>Recommendation (rule fixed before any result; confirmed on {r['clips']} unseen test fashion clips): send the garment
tagger the {NAMES.get(rec, rec)} ({rec}), one call per video.</b> Taxonomy F1 {r['taxonomy_f1']}
[{float(r['f1_lo']):.2f}-{float(r['f1_hi']):.2f}]; {float(r['usd_per_10s_nocache']) * 360:.2f} USD per hour of video
(introductory price, no cache discount); {s[rec]['cost_per_1000_videos']} USD per 1,000 videos as billed (these clips
average 13 s).</p><ul>{others}{dg}
<li>What goes wrong: mostly missed garments, not wrong ones. Precision {r['precision']}, recall {r['recall']}; it lists
{r['families_per_video']} families per video against {r['gt_families_per_video']} in the GT. Shoes are found least
(recall {r['recall_footwear']}).</li>
<li>4b, prompt size: the prompt text is {p_lo}-{p_hi}% of a call's cost, thinking and output {o_lo}-{o_hi}% (test).
Shortening the prompt cannot save much: not worth doing.</li></ul></div>"""


def main():
    dev, test = rows("dev", "scores.csv"), rows("test", "scores.csv")
    dev_same = rows("dev", "scores_same_clips.csv")
    dev_new, test_new = [r for r in dev if r["group"] == "new"], [r for r in test if r["group"] == "new"]
    charts = {
        "test_main": rep.chart_cost(test_new, f"Test: same prompt and model, only the input changes ({test_new[0]['clips']} "
                                              f"fashion clips; bars = 95% range)"),
        "dev_main": rep.chart_cost(dev_new, f"Dev: same prompt and model, only the input changes ({dev_new[0]['clips']} "
                                            f"fashion clips; bars = 95% range)"),
        "dev_ctx": rep.chart_cost([r for r in dev_same if r["group"] != "reference"],
                                  f"Dev context: every prediction on the same {dev_same[0]['clips']} clips "
                                  f"(grey = existing runs, other prompts)", group_new=True) if dev_same else "",
        "test_kinds": rep.chart_kinds(test_new), "dev_kinds": rep.chart_kinds(dev_new)}

    def page(with_frames):
        cases = ""
        if with_frames:
            full = (OUT / "test" / "report.html").read_text() if (OUT / "test" / "report.html").exists() else ""
            m = re.search(r"<h2>Where the inputs disagree most</h2>(.*?)<h2>Limits</h2>", full, re.S)
            cases = ("<h2>8. Example clips where the inputs disagree most (test)</h2>" + m.group(1)) if m else ""
        return f"""<!doctype html><html><head><meta charset="utf-8"><title>Step 4: garment extraction input</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1d1f23;line-height:1.45}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0}}td,th{{border:1px solid #dde0e5;padding:4px 6px;vertical-align:top}}
th{{background:#f3f4f6}}tr.new td{{background:#eef4ff}}tr.ref td{{color:#888}}td.what{{font-size:11px;color:#555;max-width:260px}}
.answer{{background:#f2f7ff;border:1px solid #cfe0ff;border-radius:10px;padding:6px 16px;margin:14px 0}}
.case{{border:1px solid #e3e5e8;border-radius:8px;padding:8px 12px;margin:10px 0}}.small{{font-size:12px;color:#666}}
.tag{{display:inline-block;background:#eef4ff;border-radius:4px;padding:1px 6px;font-size:12px}}h2{{margin-top:30px}}</style></head><body>
<h1>Step 4: what should the garment tagger see?</h1>
<p><span class="tag">experiment</span> Fashion in Motion, ETH Data Science Lab, 8 Dec 2026. Same tagger for every input:
Inditex's tagging prompt + Juan Carlos's video note (prompt v2, exactly as used to draft the garment ground truth),
Gemini 3.8 Flash, temperature 0, one call per video, first 20 s. Only the input changes. Answer key: Juan Carlos's
garment ground truth (family level). Clips: Vassili's frozen v3 split (Henrique's reviewed labels); chosen on dev, confirmed
once on test. Small diagnostic sets with exact counts below: not a validated result.</p>
{answer_box()}
<h2>1. What ran</h2>{runs_table()}
<p class="small">Inputs: V whole 20 s clip (1 frame/s + audio) · U4/U8 4 or 8 evenly spaced full-resolution frames · P4 up to 4
keyframes from Chris's modular pipeline (YOLO pose, tracking, protagonist; the frames MD uses) · VP4 V + P4 · H the human keyframes
(all labellers; not available in production) · V2 identical repeat of V (measures noise). Existing predictions scored at no
cost on dev: DG/DGF Decisions API garments (Chris, 20 s / full length), BG/AG Gemini garment lists (23 Nov bench), IH Inditex's
own method, one call per image on the human keyframes (1 Dec). Decision rule fixed in PROTOCOL.md before any result.</p>
<h2>2. Test: the confirmation ({test_new[0]['clips']} fashion clips, never used to choose)</h2>
<img src="{charts['test_main']}" style="width:100%">{score_table(test)}
<h3>Paired with the whole video (same clips)</h3>{paired_list('test')}
{md_to_html(md_section('test', 'Shortlist'))}
<h2>3. Dev: the selection ({dev_new[0]['clips']} fashion clips)</h2>
<img src="{charts['dev_main']}" style="width:100%">{score_table(dev)}
<h3>Shortlist for test, by the rule fixed before the results</h3>{md_to_html(md_section('dev', 'Shortlist'))}
<h3>Paired with the whole video (same clips)</h3>{paired_list('dev')}
{f'<h3>Context: the existing runs on the same clips</h3><img src="{charts["dev_ctx"]}" style="width:100%">{score_table(dev_same)}' if dev_same else ''}
<h2>4. By Henrique's video type</h2><h3>Test</h3>{by_type_table('test')}<h3>Dev</h3>{by_type_table('dev')}
<p class="small">RUNWAYS_EVENTS = runway and red-carpet clips (many people, far shots). NOT_FASHION (Henrique) = ground-truth clips
Henrique now calls not fashion (e.g. bridal, interviews): kept out of the main score.</p>
<h2>5. Which kinds of items each input finds</h2><img src="{charts['test_kinds']}" style="width:100%">
<img src="{charts['dev_kinds']}" style="width:100%">
<h2>6. Step 4b: where the money goes (mean per call)</h2>
<p><b>Read this: the test table, row V (the recommended input). "prompt text share of cost" is the most that shortening the
prompt could ever save; "output+thinking share" is what a shorter prompt does not touch.</b></p>
<h3>Test</h3>{md_to_html([ln for ln in md_section('test', 'Where the money goes') if ln.startswith('|')])}
<h3>Dev (supporting: V and V2 are identical requests; they differ only in how much of the prompt Google had cached)</h3>
{md_to_html([ln for ln in md_section('dev', 'Where the money goes') if ln.startswith('|')])}
<p>Google caches a prompt it has just seen and bills cached tokens at 10% of the price: the identical dev runs V and V2 differ
only in how much was cached. With one call per video the model's thinking and answer are most of the cost, so a shorter prompt
can save little. 4b was a cost question (Juan Carlos, 1 Dec: "if it's not much, don't waste time"): answered by measurement, no
extra run. Whether a shorter prompt changes quality was not tested (no reason to change Inditex's prompt).</p>
<h2>7. Context from the team's other results (interpretation)</h2><ul>
<li>Chris and Vassili (classification): more or richer input did not buy accuracy; the same holds here for garments.</li>
<li>Chris (4 Dec): Decisions API garments 0.44 on 20 s and 0.43 on the full video: more video did not help either.</li>
<li>Chris's YOLO keyframes are his best input for the video type (MD) but the weakest for garments here: the pipeline often
keeps 1-2 frames centred on the person, enough for the type, not for every shoe and accessory.</li>
<li>Juan Carlos (ground truth): video + keyframes looked slightly better than video alone with Gemini Pro; same direction here
(VP4), within noise. Small accessories were Pro's main misses in his blind check; shoes and accessories are the main misses here.</li>
<li>Vassili (classification): the prompt wording moved accuracy from 0.69 to 0.90 on test. The input is not the lever for
garments; the prompt (e.g. Juan Carlos's proposed "check each person for shoes and accessories" rule) is the untested next one.</li></ul>
{cases}
<h2>9. Limits</h2><ul>
<li>The answer key is Gemini Pro's draft, corrected by hand: the uncorrected drafts score 0.97-0.99 against it. Scores measure
agreement with that answer key; it favours Gemini-like answers. Juan Carlos's blind check (10 clips): Pro F1 0.75.</li>
<li>Family level only (dress, bag, heels...): colours, materials and other attributes are not scored.</li>
<li>One run per input; the identical repeat (V2) moved Taxonomy F1 by about 0.02.</li>
<li>The prompt tells the model the clip's human video type (as when the answer key was drafted): equal for all inputs, slightly
optimistic against a real pipeline where stage 1 supplies it.</li>
<li>Model: gemini-3.8-flash, because Inditex's production model (gemini-3.6-flash, named in their prompt file) is not available on
our project; same prompt and temperature.</li>
<li>Google's content filter blocked 2 calls (1 dev U8, 1 test VP4), both with separate images; counted as failures, not hidden.</li></ul>
<h2>10. Files and how to reproduce</h2><p class="small">Folder garments_step4_2026-12-08/: PROTOCOL.md (rule + amendment),
results/&lt;split&gt;/*.jsonl (every call: tokens, latency, answer), out/&lt;split&gt;/scores.md|csv, paired_vs_V.csv,
by_video_type.csv, per_clip.csv, family_recall.csv, STRATEGIES_garments.csv (Chris's columns), sweep_garments.csv (Vassili's
columns). Commands: 1_prepare_inputs.py, 2_pipeline_keyframes.py, 3_tag.py (paid), 4_score.py, 7_full_report.py.</p>
</body></html>"""
    (OUT / "step4_report.html").write_text(page(True))
    (OUT / "step4_report_share.html").write_text(page(False))
    print("wrote out/step4_report.html (with frames: keep local) and out/step4_report_share.html (no frames)")


if __name__ == "__main__":
    main()
