import base64
import csv
import html
import json
import random

from common import HERE, clip_path, eval_clips, gt_labels, inditex_labels, load_draft

N = 20
SEED = 20261208
UNDERWEAR = {"BRAS", "PANTIES", "SHAPEWEAR", "BODIES", "SWIMWEAR", "PAJAMAS & LOUNGEWEAR"}
FOOTWEAR = {"SHOES", "SNEAKERS", "HEELS", "FLATS & LOAFERS", "SANDALS", "BOOTS & ANKLE BOOTS"}
ACCESSORIES = {"BAGS", "JEWELRY", "GLASSES", "BELTS", "HEAD ACCESSORIES", "SCARVES & WRAPS", "OTHER ACCESSORIES"}

RULES = """<b>What to tick (Inditex's rules, applied to the whole 20 s)</b> (Juan Carlos's notebook, word for word):
<ul><li>Items worn by <b>women</b> who are a <b>main subject</b> (posing, facing the camera, the clear focus of the shot;
on a runway, the models). Not men, children, unclear people, or bystanders in the background.</li>
<li><b>Standalone items staged as the subject</b> (held up to the camera, laid out as a product shot).</li>
<li><b>Not</b> items on racks, shelves or in a closet, not items in ad graphics, posters or a photo of a magazine,
not items you cannot really see (only tick a family if the visible part clearly shows it).</li>
<li>Each family once, even if there are several items of it. Mark <b>unsure</b> if you cannot decide (say why).</li></ul>
<b>His extra labelling rules (3 Dec):</b> use the whole video, not one frame · tick items worn as part of a look shown
(even if the look is not the point of the video), not items only glimpsed in passing (underwear while changing, a split
second in a transition) · small accessories only if you can clearly see what it is in at least one moment · odd designs:
pick the family closest by what the piece does · top vs upper part of a dress that no moment settles: tick neither,
unsure, note both · far or tiny shots: only what you can clearly identify · commentator cut-outs / picture-in-picture are
never tagged; the look being commented on is · interviewers fully in the shot count, partly visible ones do not ·
<b>look-alikes:</b> SHIRTS = woven, buttons down the front + collar; T-SHIRTS = plain knit tee, no buttons; TOPS =
everything else on the upper body; SWEATSHIRTS = thick knit, ribbed cuffs."""


def b64(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def main():
    draft = load_draft()
    fams = draft.garments()
    ind = inditex_labels()
    fashion = [c for c in eval_clips("dev") if ind.get(c) != "NOT_FASHION"]
    jcm_blind = sorted(json.loads(q.read_text())["clip_id"]
                       for q in (HERE / "ref" / "garment_gt" / "labels_blind" / "jumeyer").glob("*.json"))
    overlap = [c for c in fashion if c in jcm_blind]
    rest = [c for c in fashion if c not in overlap]
    chosen = overlap + random.Random(SEED).sample(rest, N - len(overlap))
    random.Random(SEED + 1).shuffle(chosen)
    out = HERE / "blind"
    out.mkdir(exist_ok=True)
    with (out / "blind_clips.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "clip_id", "in_jcm_blind_set", "inditex_type"])
        for i, c in enumerate(chosen, 1):
            w.writerow([i, c, c in overlap, ind[c]])

    groups = [("Clothing", [g for g in fams if g not in UNDERWEAR | FOOTWEAR | ACCESSORIES]),
              ("Footwear", [g for g in fams if g in FOOTWEAR]), ("Accessories", [g for g in fams if g in ACCESSORIES]),
              ("Underwear, swim, lounge", [g for g in fams if g in UNDERWEAR])]
    labels = gt_labels()
    cards = []
    for i, c in enumerate(chosen, 1):
        video = clip_path(c)
        rel = "../" + str(video.relative_to(HERE)) if video.is_relative_to(HERE) else \
            "../../" + str(video.relative_to(HERE.parent))
        kfs = sorted((HERE / "inputs" / "H_all" / c).glob("frame_*.jpg"))
        imgs = "".join(f'<figure><img src="{b64(q)}"><figcaption>{q.stem.split("_t")[-1]}</figcaption></figure>'
                       for q in kfs)
        boxes = "".join(
            f'<div class="grp"><div class="gh">{gname}</div>' + "".join(
                f'<label><input type="checkbox" data-f="{html.escape(g)}"> {html.escape(g.title())}</label>' for g in gs)
            + "</div>" for gname, gs in groups)
        cards.append(f"""<section class="card" data-clip="{c}" id="c{i}">
<h2>{i} / {len(chosen)} <span class="id">{c[:8]}</span> <span class="vt">{html.escape(labels[c]['video_type'])}</span></h2>
<div class="media"><video src="{rel}" controls muted loop playsinline preload="metadata"></video>
<div class="kf">{imgs}<p class="small">hand-picked keyframes (all labellers); watch the video for the rest of the 20 s</p></div></div>
<div class="boxes">{boxes}</div>
<div class="row"><label><input type="checkbox" class="unsure"> unsure</label>
<input type="text" class="note" placeholder="note (why unsure, what was hard)"></div></section>""")

    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Blind garment labels (20 dev clips)</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1200px;margin:20px auto;color:#1d1f23}}
.rules{{background:#f6f7f9;border-radius:8px;padding:10px 14px;font-size:13px;line-height:1.45}}
.card{{border:1px solid #dfe2e6;border-radius:10px;padding:10px 14px;margin:16px 0}}.card.done{{border-color:#3bb273;background:#f6fbf7}}
h2{{font-size:16px;margin:4px 0}}.id{{color:#888;font-weight:normal}}.vt{{font-size:12px;background:#eef4ff;padding:1px 6px;border-radius:4px}}
.media{{display:flex;gap:12px;align-items:flex-start}}video{{height:360px;border-radius:6px;background:#000}}
.kf{{flex:1}}figure{{display:inline-block;margin:2px}}figure img{{height:170px;border-radius:4px}}figcaption{{font-size:11px;color:#666}}
.boxes{{display:flex;gap:18px;flex-wrap:wrap;margin-top:8px}}.grp label{{display:block;font-size:13px;line-height:1.7}}
.gh{{font-weight:600;font-size:12px;color:#555;margin-bottom:2px}}.row{{margin-top:6px}}.note{{width:60%;margin-left:12px}}
.small{{font-size:12px;color:#666}}#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee;z-index:2}}
button{{font-size:14px;padding:6px 14px;border-radius:6px;border:1px solid #2a6fdb;background:#2a6fdb;color:#fff;cursor:pointer}}</style></head><body>
<div id="bar"><b>Blind garment labels</b>: 20 dev clips · <span id="count">0</span> marked done ·
<button onclick="exportCsv()">Export CSV</button> <span class="small">then move blind_hposada.csv into garments_step4_2026-12-08/blind/</span></div>
<p class="small">No model answer and no ground truth are shown anywhere on this page. Tick what you see; a clip counts as done once
you tick anything, mark unsure, or tick "nothing to tag". Progress is saved in this browser.</p>
<div class="rules">{RULES}</div>
{''.join(cards)}
<script>
const KEY = "blind_hposada_2026-12-08";
let store = {{}};
try {{ store = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ store = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} }}
document.querySelectorAll(".card").forEach(card => {{
  const c = card.dataset.clip;
  const row = card.querySelector(".row");
  const none = document.createElement("label");
  none.innerHTML = '<input type="checkbox" class="none"> nothing to tag (no woman as main subject / nothing staged)';
  none.style.marginLeft = "14px"; row.insertBefore(none, row.querySelector(".note"));
  const s = store[c] || {{fams: [], unsure: false, none: false, note: ""}};
  card.querySelectorAll("input[data-f]").forEach(b => b.checked = s.fams.includes(b.dataset.f));
  card.querySelector(".unsure").checked = s.unsure; card.querySelector(".none").checked = s.none;
  card.querySelector(".note").value = s.note;
  const update = () => {{
    store[c] = {{fams: [...card.querySelectorAll("input[data-f]:checked")].map(b => b.dataset.f),
                unsure: card.querySelector(".unsure").checked, none: card.querySelector(".none").checked,
                note: card.querySelector(".note").value, at: new Date().toISOString()}};
    save(); mark();
  }};
  card.querySelectorAll("input").forEach(i => i.addEventListener("change", update));
  card.querySelector(".note").addEventListener("input", update);
}});
function mark() {{
  let n = 0;
  document.querySelectorAll(".card").forEach(card => {{
    const s = store[card.dataset.clip]; const done = s && (s.fams.length || s.unsure || s.none);
    card.classList.toggle("done", !!done); n += done ? 1 : 0;
  }});
  document.getElementById("count").textContent = n;
}}
mark();
function exportCsv() {{
  const esc = v => '"' + String(v).replace(/"/g, '""') + '"';
  const lines = ["clip_id,garments,unsure,nothing_to_tag,note,labeled_at"];
  document.querySelectorAll(".card").forEach(card => {{
    const c = card.dataset.clip, s = store[c];
    if (!s) return;
    lines.push([c, esc(s.fams.slice().sort().join("|")), s.unsure, s.none, esc(s.note || ""), s.at || ""].join(","));
  }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {{type: "text/csv"}}));
  a.download = "blind_hposada.csv"; a.click();
}}
</script></body></html>"""
    (out / "blind_labelling.html").write_text(page)
    print(f"blind/blind_labelling.html: {len(chosen)} clips ({len(overlap)} also in Juan Carlos's blind set) -> "
          f"blind/blind_clips.csv")


if __name__ == "__main__":
    main()
