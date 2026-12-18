"""Labels shared by every configuration. Frozen before the first scored run."""
import csv

from bench import SECRETS

# Video type ground truth: `category` in secrets/splits_v3_full.csv (Inditex-reviewed labels, 6 categories,
# guide v5-six-categories-2026-12-04; see labelling/splits_v3.md). Official spellings "RUNWAYS/EVENTS" and
# "NOT FASHION" are RUNWAYS_EVENTS and NOT_FASHION in code (no slash or space in column and file names).
VIDEO_TYPES = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "RUNWAYS_EVENTS", "FASHION_COMMENTARY", "NOT_FASHION"]
NEGATIVE = {"NOT_FASHION"}                    # reject
POSITIVE = set(VIDEO_TYPES) - NEGATIVE        # keep, extract garments
OFFICIAL_NAME = {**{t: t for t in VIDEO_TYPES}, "RUNWAYS_EVENTS": "RUNWAYS/EVENTS", "NOT_FASHION": "NOT FASHION"}

# Official category definitions (Inditex table, 2026-12): question, description, examples.
DEFINITIONS = {
    "HAUL": (
        "What am I trying on / what have I bought?",
        "Videos whose main focus is people trying on multiple garments or showing clothing and fashion items "
        "they have bought or received. Important rule: videos of people trying on clothes in store fitting "
        "rooms also belong to HAUL (even though they haven't left the store yet, the action is a try-on haul).",
        '"Zara haul", try-on haul at home, fitting room try-on session, clothing unboxing, PR haul, '
        '"everything I bought / tried on".'),
    "SHOPPING_DISCOVERY": (
        "What is available inside the store?",
        "Any video filmed inside a physical store (or browsing an online store) whose focus is showing the "
        "products available on the floor: items on racks, shelves, tables, or mannequins, new arrivals, store "
        "walkthroughs, or in-store stylists/staff combining and presenting garments from the shop (without "
        "being a personal fitting-room try-on).",
        '"Come shopping with me", "New in Zara", store walkthrough showing racks and mannequins, '
        "staff/stylists pairing garments inside the store, new collection arrivals on display."),
    "OUTFIT_STYLING": (
        "How is an outfit worn, posed, or styled?",
        "Videos whose main focus is showing, posing in, building, or inspiring looks and ways of wearing "
        "garments. This includes casual videos showing an outfit, people posing to showcase their look, "
        "brand/advertising campaigns where the clear goal is to display the outfit, outfit inspiration, and "
        '"how to style" combinations.',
        '"Outfit of the day (OOTD)", fit check, someone posing to show their look, "how I style this jacket '
        'with...", outfit inspo, clothing-focused GRWM, fashion brand campaign/editorial showcasing outfits.'),
    "RUNWAYS_EVENTS": (
        "What is being shown on runways, red carpets, or major events?",
        "Videos whose main visual content is fashion shows/runways or special high-profile events, without an "
        "external creator analyzing or reacting to them. This includes runway walks, backstage/presentation "
        "clips, red carpet arrivals, photo calls, and major galas or award shows.",
        "Runway show clips (with or without music), models walking the catwalk, Oscars / Met Gala / Cannes red "
        "carpet looks, celebrity arrivals and photo calls at special events."),
    "FASHION_COMMENTARY": (
        "What is being said, analyzed, or predicted about fashion?",
        "Videos whose main value comes from talking about, analyzing, or commenting on fashion. This includes "
        'creators discussing upcoming trends ("what will be in style"), reacting to or critiquing runway shows, '
        "analyzing or rating other people's/celebrities' outfits, fashion reviews, fashion history, and "
        "industry news.",
        '"Trends we will see everywhere this season", creator commenting on a runway show, rating Met Gala '
        "outfits, analyzing 90s fashion, garment quality reviews, fashion news commentary."),
    "NOT_FASHION": (
        "Fashion is not the subject (or is out-of-scope).",
        "Videos where dressed people appear, but fashion plays no relevant role in the purpose of the content. "
        "Scope exclusion: videos focused on wedding dresses / bridalwear or costumes / cosplay / fancy dress "
        "must also be classified as NOT_FASHION, as they are outside our trend-detection scope.",
        "Storytime while dressed, comedy, dance, workouts, travel, lifestyle, interviews about non-fashion "
        "topics, wedding dress shopping/try-ons, bridal shows, Halloween/carnival costumes."),
}
assert list(DEFINITIONS) == VIDEO_TYPES
# Official rules on top of the table ("How to differentiate key borderline cases"). Only the Inditex text:
# nothing here comes from the labelled clips or from results.
PRINCIPLE = "Classification is based on the primary action and intent shown in the video."
SCOPE_RULE = ("Videos focused on wedding dresses / bridalwear or on costumes / cosplay / fancy dress are "
              "NOT_FASHION, even when clothing is their subject.")
BORDERLINE = {
    ("RUNWAYS_EVENTS", "FASHION_COMMENTARY"):
        "Raw footage or a montage of models walking a runway or celebrities posing at an event is "
        "RUNWAYS_EVENTS. A person talking to the camera (or via voiceover) giving their opinion, critique, or "
        "trend breakdown of that runway or red carpet is FASHION_COMMENTARY.",
    ("SHOPPING_DISCOVERY", "HAUL"):
        "Inside a store: filming shelves, racks, mannequins, or a stylist holding up/combining pieces on the "
        "shop floor is SHOPPING_DISCOVERY. Filming oneself wearing and testing different garments in the "
        "store's fitting room mirror is HAUL.",
    ("OUTFIT_STYLING", "HAUL"):
        "Showing how to combine a garment, posing in a complete look, or a brand campaign highlighting an "
        "outfit is OUTFIT_STYLING. Unpacking bags or trying on several newly bought/selected pieces one after "
        "another to show what was picked up is HAUL.",
}
RULES = " ".join([PRINCIPLE, *BORDERLINE.values(), SCOPE_RULE])

# Garments worn by the main subject(s) = FAMILY level of the official Inditex woman taxonomy, minus the
# families that are not worn. No ground truth exists yet: predicted and saved, not scored, until
# bench/garments_gt.csv (clip_id,garments as "DRESSES|BAGS") is added.
TAXONOMY_CSV = SECRETS / "itx_clothing_woman_taxonomy.csv"
NOT_WORN = {"HAIR", "HOME", "MAKE UP & SKINCARE", "PERFUMES & FRAGRANCES"}
with TAXONOMY_CSV.open(encoding="utf-8-sig") as _f:
    GARMENTS = sorted({r["FAMILY"] for r in csv.DictReader(_f)} - NOT_WORN)
