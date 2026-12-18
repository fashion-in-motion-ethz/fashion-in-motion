"""Stage 11 - tag the exported crops with a garment tagger (Gemini by default).

Each manifest item has up to three images (person, top, bottom). The full frame is not tagged: it shows
the whole scene, not one garment. `tag.regions` chooses which crops are sent.

In:  manifest.json (+ crops/)
Out: tags.json  (the manifest items, each with tags: {region: {attribute: [value, confidence]}})
"""
from concurrent.futures import ThreadPoolExecutor

from ..tagger import make_tagger

NAME = "tag"
REQUIRES = ["manifest.json"]
PRODUCES = ["tags.json"]


def run(run, cfg):
    c = cfg["tag"]
    tagger = make_tagger(cfg)
    manifest = run.read("manifest.json")
    jobs = [(i, region, run.path(it["images"][region]))
            for i, it in enumerate(manifest["items"]) for region in c["regions"] if region in it["images"]]
    with ThreadPoolExecutor(c.get("workers", 8)) as pool:    # the model call is network-bound
        results = list(pool.map(lambda j: tagger.tag(j[2], j[1]), jobs))
    items = [{**{k: it[k] for k in ("scene", "track", "frame_idx", "t")}, "tags": {}} for it in manifest["items"]]
    for (i, region, _), tags in zip(jobs, results):
        items[i]["tags"][region] = {a: list(v) for a, v in tags.items()}
    n_images = len(jobs)
    run.write("tags.json", {"video": manifest["video"], "backend": c["backend"], "model": c.get("model"),
                            "items": items})
    return {"items": len(items), "images_tagged": n_images}
