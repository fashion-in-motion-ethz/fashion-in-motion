"""What the Video Intelligence configurations share: mapping table, rules, request and parsing.
The API takes no prompt and no custom taxonomy: its generic labels go through a fixed mapping table
and fixed rules. Unmapped labels are dropped. Frozen: never tune them on the sampled clips.

Two tasks, like the Gemini configurations:
  classify  LABEL_DETECTION only                        -> video type
  combined  LABEL_DETECTION + PERSON_DETECTION (attrs)  -> video type + garments
The video type uses labels only in both, so person detection only adds garments (and its cost)."""
import threading
import time

from bench.result import Result
from bench.taxonomy import GARMENTS

MIN_CONF = 0.5          # labels and attributes below this confidence are ignored
TIMEOUT_S = 600         # long-running operation
FEATURES = {"classify": ["LABEL_DETECTION"], "combined": ["LABEL_DETECTION", "PERSON_DETECTION"]}

# API label or person-attribute value (lower case) -> FAMILY of the official taxonomy.
# Ambiguous labels (suit, lingerie, clothing, outerwear) are left out on purpose: they are dropped.
LABEL_MAP = {
    "t-shirt": "T-SHIRTS", "shirt": "SHIRTS", "dress shirt": "SHIRTS",
    "top": "TOPS", "blouse": "TOPS", "crop top": "TOPS", "tank top": "TOPS", "polo shirt": "TOPS",
    "sweater": "SWEATERS", "jumper": "SWEATERS", "cardigan": "SWEATERS",
    "sweatshirt": "SWEATSHIRTS", "hoodie": "SWEATSHIRTS",
    "jacket": "JACKETS", "leather jacket": "JACKETS", "jean jacket": "JACKETS",
    "coat": "COATS", "overcoat": "COATS", "trench coat": "TRENCHES", "puffer jacket": "PUFFERS",
    "blazer": "BLAZERS", "vest": "VESTS", "waistcoat": "VESTS",
    "dress": "DRESSES", "day dress": "DRESSES", "cocktail dress": "DRESSES", "gown": "DRESSES",
    "skirt": "SKIRTS", "miniskirt": "SKIRTS", "trousers": "PANTS", "pants": "PANTS",
    "jeans": "JEANS", "denim": "JEANS", "shorts": "SHORTS & BERMUDAS", "jumpsuit": "JUMPSUITS",
    "bodysuit": "BODIES", "swimwear": "SWIMWEAR", "swimsuit": "SWIMWEAR", "bikini": "SWIMWEAR",
    "brassiere": "BRAS", "nightwear": "PAJAMAS & LOUNGEWEAR", "pajamas": "PAJAMAS & LOUNGEWEAR",
    "footwear": "SHOES", "shoe": "SHOES", "boot": "BOOTS & ANKLE BOOTS", "sneakers": "SNEAKERS",
    "sandal": "SANDALS", "high heels": "HEELS", "ballet flat": "FLATS & LOAFERS", "loafer": "FLATS & LOAFERS",
    "handbag": "BAGS", "bag": "BAGS", "shoulder bag": "BAGS", "hat": "HEAD ACCESSORIES",
    "cap": "HEAD ACCESSORIES", "headgear": "HEAD ACCESSORIES", "scarf": "SCARVES & WRAPS", "belt": "BELTS",
    "sunglasses": "GLASSES", "glasses": "GLASSES", "eyewear": "GLASSES",
    "jewellery": "JEWELRY", "necklace": "JEWELRY", "earrings": "JEWELRY",
    "tie": "OTHER ACCESSORIES", "glove": "OTHER ACCESSORIES", "tights": "OTHER ACCESSORIES",
}
assert set(LABEL_MAP.values()) <= set(GARMENTS)

# Video type from labels: first matching rule wins.
TYPE_RULES = [
    ("RUNWAYS_EVENTS", {"runway", "fashion show", "catwalk", "haute couture", "fashion week"}),
    ("HAUL", {"shopping bag", "unboxing", "packaging and labeling", "paper bag", "parcel"}),
    ("SHOPPING_DISCOVERY", {"retail", "boutique", "shopping", "shopping mall", "outlet store",
                            "clothing store", "clothes hanger"}),
]
OUTFIT_HINTS = {"fashion", "fashion design", "fashion model", "street fashion", "outfit", "photo shoot",
                "fashion accessory"}   # + at least one clothing label (in LABEL_MAP) -> OUTFIT_STYLING


def frozen(task):
    return {"task": task, "features": FEATURES[task], "label_mode": "SHOT_AND_FRAME_MODE", "min_conf": MIN_CONF,
            "label_map": LABEL_MAP, "type_rules": [[t, sorted(k)] for t, k in TYPE_RULES],
            "outfit_hints": sorted(OUTFIT_HINTS)}


_client, _lock = None, threading.Lock()


def client():
    global _client
    with _lock:
        if _client is None:
            from google.cloud import videointelligence_v1 as vi
            _client = vi.VideoIntelligenceServiceClient()
    return _client


def video_type(labels):
    for vtype, keys in TYPE_RULES:
        if keys & labels:
            return vtype
    if OUTFIT_HINTS & labels and any(x in LABEL_MAP for x in labels):
        return "OUTFIT_STYLING"
    return "NOT_FASHION"


def predict(clip, task):
    from google.cloud import videointelligence_v1 as vi

    context = vi.VideoContext(
        label_detection_config=vi.LabelDetectionConfig(label_detection_mode=vi.LabelDetectionMode.SHOT_AND_FRAME_MODE))
    if task == "combined":
        context.person_detection_config = vi.PersonDetectionConfig(
            include_bounding_boxes=True, include_attributes=True, include_pose_landmarks=False)
    source = {"input_uri": clip.gs_uri} if clip.gs_uri else {"input_content": clip.video_bytes()}
    request = {  # what annotate_video receives (video bytes -> size + sha256)
        "api": "annotate_video", "features": FEATURES[task], "video": clip.video_ref(),
        "video_context": vi.VideoContext.to_dict(context)}
    t0 = time.perf_counter()
    try:
        op = client().annotate_video(request={
            "features": [getattr(vi.Feature, f) for f in FEATURES[task]], **source, "video_context": context})
        res = op.result(timeout=TIMEOUT_S)   # the request ends when the operation completes
    except Exception as e:
        e.request = request   # logged with the error by the backbone
        raise
    latency = time.perf_counter() - t0

    ann = res.annotation_results[0]
    if ann.error.message:
        raise RuntimeError(f"annotation error {ann.error.code}: {ann.error.message}")
    labels = set()
    for group in (ann.segment_label_annotations, ann.shot_label_annotations, ann.frame_label_annotations):
        for lab in group:
            conf = max([s.confidence for s in lab.segments] + [f.confidence for f in lab.frames], default=0)
            if conf >= MIN_CONF:
                labels |= {lab.entity.description.lower()} | {c.description.lower() for c in lab.category_entities}
    garments = []
    if task == "combined":
        attrs = set()
        for person in ann.person_detection_annotations:
            for track in person.tracks:
                objects_attrs = [a for o in track.timestamped_objects for a in o.attributes]
                for a in objects_attrs + list(getattr(track, "attributes", [])):
                    if a.confidence >= MIN_CONF:
                        attrs.add(a.value.lower())
        garments = sorted({LABEL_MAP[x] for x in labels | attrs if x in LABEL_MAP})
    return Result(video_type=video_type(labels), garments=garments, latency_s=latency,
                  usage=estimate_usage(clip, task), raw=vi.AnnotateVideoResponse.to_dict(res), request=request)


def estimate_usage(clip, task):
    # billed per minute of video and per feature; the response has no billed-duration field
    return {"video_minutes": clip.duration_s / 60, "features": FEATURES[task]}
