import csv
import importlib.util
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


def p(rel):
    return (HERE / rel).resolve()


def splits():
    with p(CONFIG["splits_file"]).open() as f:
        return {r["clip_id"]: r for r in csv.DictReader(f)}


def gt():
    with p(CONFIG["gt"]["file"]).open() as f:
        return {r["clip_id"]: sorted(g for g in r["garments"].split("|") if g) for r in csv.DictReader(f)}


def gt_labels():
    return {q.stem: json.loads(q.read_text()) for q in p(CONFIG["gt"]["labels_dir"]).glob("*.json")}


def splits_v3():
    with p(CONFIG["splits_v3_file"]).open() as f:
        return {r["clip_id"]: r["split"] for r in csv.DictReader(f)}


def inditex_labels():
    with p(CONFIG["inditex_labels_file"]).open() as f:
        return {r["clip_id"]: r["category"] for r in csv.DictReader(f)}


def eval_clips(split):
    sp = splits_v3()
    return sorted(c for c in gt() if sp.get(c) == split)


def clip_path(cid):
    for d in CONFIG["clip_dirs"]:
        q = p(d) / f"{cid}.mp4"
        if q.exists():
            return q
    return None


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def frames(input_name, cid):
    d = HERE / "inputs" / input_name / cid
    return sorted(d.glob("frame_*.jpg")) if d.exists() else []


def frames_dir_name(input_name):
    spec = CONFIG["inputs"][input_name]
    return {"uniform": f"U{spec.get('n')}", "pipeline": "P4", "human": "H_all"}.get(spec["frames"])


def load_draft():
    spec = importlib.util.spec_from_file_location("draft", p(CONFIG["draft_py"]))
    draft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(draft)
    draft.INDITEX_PROMPT = p(CONFIG["inditex_prompt"])
    draft.TAXONOMY_CSV = p(CONFIG["taxonomy"])
    return draft


def price(model, usage, tier):
    pin, pcached, pout = CONFIG["prices"][model][tier]
    tin = usage.get("input_tokens", 0)
    cached = usage.get("cached_tokens", 0) or 0
    tout = usage.get("output_tokens", 0) + usage.get("thinking_tokens", 0)
    return ((tin - cached) * pin + cached * pcached + tout * pout) / 1e6
