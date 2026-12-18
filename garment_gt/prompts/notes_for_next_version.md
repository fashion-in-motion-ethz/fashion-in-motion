# Notes for the next prompt version (v3)

Rules and example clips collected while correcting the drafts. When we make v3: copy `video_note_v2.txt` to
`video_note_v3.txt` (and `preface_v2.txt` to `preface_v3.txt`), add the agreed rules, set `PROMPT_VERSION = "v3"` in
`draft.py`, re-run the pilot and check the model follows them.

The same rules must also go into the benchmark's garment prompt (`bench/configs/_gemini_common.py`), so the
benchmark models are scored on the same rules as the ground truth.

## Labelling rules we follow for the ground truth (2026-12-03)

On top of Inditex's prompt rules (women who are main subjects, staged standalone items, no racks, no bystanders).
Always use the whole video, not one frame: another moment often settles the doubt.

1. **Looks vs glimpses.** Tick every item worn as part of a look shown in the video (even if the look is not the
   point of the video, e.g. pyjamas in a jewellery haul) or presented to the viewer. Don't tick items only glimpsed
   in passing (underwear seen while changing, a garment seen for a split second in a transition). Underwear that is
   part of the look (e.g. briefs visible through sheer leggings) counts.
2. **Small accessories** (jewellery, hair clips, thin belts): tick only if you can clearly see what it is in at least
   one moment. If you would have to guess, leave it unticked. Never mark the clip unsure because of them.
3. **Unusual or avant-garde designs:** pick the family closest by what the piece does (which part of the body it
   covers, how it is worn): one piece over torso and legs = DRESSES (JUMPSUITS if it has legs); upper body, worn as
   outer layer = JACKETS / BLAZERS / COATS; upper body, not outerwear = TOPS; legs = PANTS / SKIRTS / SHORTS; head =
   HEAD ACCESSORIES. Never mark unsure because a design is strange.
4. **Two families the visible part cannot tell apart** (top or the upper part of a dress, skirt or the lower part
   of a dress) and no moment of the video settles it: follow Inditex's "don't guess" rule. Tick neither, mark unsure,
   note both options (e.g. "TOPS or DRESSES, bottom never visible").
5. **Far or tiny shots** (runway wide shots, models from behind, crowds): tag only families you can clearly identify;
   skip tiny or cropped figures. If the whole video is like that, an empty or short list is correct.
6. **Reaction / commentary overlays:** the commentator shown as a cut-out or small picture-in-picture ("floating
   head", often with a microphone) over the content is never tagged, whatever their gender. The look being commented
   on (photo, runway clip, editorial shown behind them) is tagged as usual. A creator filmed full frame as the
   subject of the video is not an overlay and counts as usual.
6b. **Interviewers in the scene** (red carpet, street-style interviews): an interviewer shown like the others
   (full or most of the figure, in the composition of the shot, e.g. standing next to the guest in front of the
   backdrop) is a main subject: tag as usual. An interviewer only partly in frame (an arm with a microphone, the back
   of the head, cut off at the edge) is a bystander: don't tag. Inditex's gender rule still applies to everyone:
   if you cannot judge a person's presentation from what is visible, leave their items out.
7. **Look-alike families** (TOPS / SHIRTS / T-SHIRTS etc.): use the cheat sheet below and pick one; no unsure.
8. **Unsure** is only for: a main garment you cannot make out at all, or not knowing whether a person or item
   counts (main subject? staged?), and for rule 4. Always say what in the note. If it is on more than ~1 in 10 clips,
   a rule is unclear: tell the team.

## Rules to add

### 1. Items only glimpsed in passing (2026-12-03)

> Tick every item that is worn as part of a look shown in the video (even if the look isn't the point of the
> video) or presented to the viewer. Don't tick items only glimpsed in passing: underwear seen while changing, or a
> garment visible for a split second during a transition.

Proposed wording for the model (video note):

> Do not tag items that are only glimpsed in passing, e.g. underwear seen while changing between outfits, or an
> item visible for a split second during a transition. Tag items worn as part of a look shown in the video (even if
> that look is not the point of the video), or presented to the viewer.

Not in Inditex's image prompt (a visible bra on a main subject would be tagged there): ask Henrique.

### 4. Reaction / commentary videos: overlays and shown content (2026-12-03)

Example: a commentator in a small cut-out (top left, holding a microphone, patterned shirt) talks over an
editorial photo of a woman in a long black double-breasted coat, light blue shirt, dark wide trousers and a belt.

Two problems with Inditex's image prompt here:
- The **commentator overlay** is a person facing the camera, so the model may treat them as a main subject and tag
  their shirt. We never want that (labelling rule 6).
- The **look being commented on** is a photo or clip shown inside the video, which Inditex's "photo of a
  reproduction" rule ("a photograph of a printed photo, a page, a poster or any other 2D reproduction ... do not
  tag") could exclude. But in commentary videos that look is exactly the content.

Proposed wording for the model (video note):

> Commentary and reaction videos: the commentator shown as a cut-out or small picture-in-picture over the content
> is not a subject: do not tag what they wear. Photos, runway clips or editorials shown in the video as the topic of
> the commentary (e.g. as a green-screen background) are the content: tag the looks in them as usual, they are not
> reproductions to exclude.

To check in the drafts: how often v2 tagged the commentator's clothes, or skipped the shown look.

## Example clips

| Clip | Type | What the draft did | Decision |
|---|---|---|---|
| 58568ce7 | HAUL (jewellery) | Tagged her pyjamas from the waking-up part of the video | Keep: worn as a look shown in the video, even if the video is about jewellery |
| d12823cd | HAUL (changing into different outfits) | Tagged a bra seen between outfits | Untick: only glimpsed while changing (rule 1) |
| c871f1de | OUTFIT_STYLING | Tagged JACKETS | Unticked in the pilot correction (reason not noted) |

## Blind check (2026-12-03, 10 clips, prompt v2, input "both")

Model vs labels made without seeing its answer: precision 72%, recall 78%, F1 0.75 (29 kept, 11 extra, 8 missed);
on the 15 corrected pilot clips it looked like 97% / 100%. Patterns to look at:
- neighbouring families: TOPS vs T-SHIRTS, SHIRTS vs T-SHIRTS (3 clips)
- accessories: the model added JEWELRY / OTHER ACCESSORIES / BAGS in 4 clips, and missed BAGS, GLASSES, HEAD
  ACCESSORIES, HEELS in one runway-like clip (6ba33093)
- PANTIES tagged in eb5fe282

With look-alike families counted as one ("grouped" score, below): precision 78%, recall 84%, F1 0.81.

### Two clips looked at closely

- **6ba33093** (outdoor runway, several models, good daylight): the model listed 11 items, but only clothes
  (3 gingham "peplum blazer + skirt" sets, 2 dresses, a top, a harness belt, a leather skirt). It missed every
  accessory: head wraps (HEAD ACCESSORIES), glasses, heels, a bag held by one model. Likely causes: many looks in
  one clip (it spends its effort on describing each outfit) and small items in low-resolution video frames with
  wide-shot keyframes. Gingham "blazer + skirt" vs "dress" is a real judgement call (we tagged dresses).
  Idea for v3: "In videos with several people or looks, check each person for accessories and footwear too
  (bags, glasses, head accessories, jewellery, shoes)." Also a reason to test higher video resolution.
- **eb5fe282** (sheer black lace set): black high-waist briefs are visible through the sheer leggings; the model
  explained "the panties are visible under the sheer pants". Under Inditex's rules this is correct (visible, worn by
  the main subject, part of the look shown the whole time): keep PANTIES. So rule 1 must not remove underwear that is
  part of the outfit, only underwear glimpsed while changing.

### 2. Comparison videos: a "bad" and a "good" outfit (2026-12-03)

Example: split screen "Wearing vs Styling" (one look crossed out, one ticked) (clip id: fill in). Left, the bad-example look: black T-shirt, black wide
pants, sandals, bracelets. Right, the recommended look: white T-shirt, sweater tied over the shoulders, black wide pants,
sunglasses, shoulder bag, heels or flats, bracelet.

- Under Inditex's image rules both women are main subjects, so both outfits are tagged.
- For trend signals only the recommended outfit is what the creator recommends; the bad-example one is shown as what NOT to do.
  Same for "before / after", "don't wear this", "dupe vs original".
- At family level the difference is small (here the bad-example look only adds SANDALS); at attribute level it is large
  (black vs white T-shirt).

For now: tag both outfits (Inditex's rule) and write a note. Do not drop items in the prompt: deciding which outfit
"counts" from captions or narration is easy to get wrong and changes what Inditex's prompt does.
Idea for v3 (only if Henrique wants it): add one field per item, e.g. `shown_as`: "recommended" | "bad example" |
"neutral", read from on-screen text and narration. The ground truth keeps all items and the trend analysis can
filter on that field later.

### 3. Group the items per outfit (2026-12-03)

Inditex's output is one flat list of items per image. In a video it would help to know which items form one
look: outfit-transition videos, runways with several models, "Wearing vs Styling" comparisons, a haul where the
person tries on several outfits. The unit should be the **outfit**, not the person: one person can wear several
outfits, and several people each wear their own.

Proposed extension (v3 experiment, not the ground truth yet):
- one extra field per item: `outfit` = "look 1", "look 2", ... or "standalone" (items presented on their own, e.g.
  held up in a haul);
- one extra top-level list `outfits`: per look, who wears it (short description), when it appears (start-end
  seconds) and, from case 2, `shown_as` = "recommended" | "bad example" | "neutral";
- an item reused across looks (same jeans with three tops) is listed in each look; the clip-level family list
  stays the union, so the family ground truth and the benchmark score do not change.

Expected difficulty: easy when looks are clearly separated (split screen, one model per runway walk, a cut between
outfits); hard with fast cuts, similar-looking people, partial changes (only the jacket changes) or crowds.
It also matches Inditex's challenge component 2 ("track each garment consistently across scene changes, same
garment = same identity").

Plan: finish the family ground truth first; then try it on ~10 clips with several looks and check the grouping by
eye before deciding to label outfits.

## Hard-to-tell families (cheat sheet for labelling)

The taxonomy does not separate these cleanly (TOPS includes "POLO SHIRT" and "BLOUSE", SHIRTS includes a
"BLOUSE-SHIRT HYBRID"). Rule of thumb we use:

| Family | Rule of thumb |
|---|---|
| SHIRTS | woven, buttons down the front and a collar (shirt, button-front blouse) |
| T-SHIRTS | plain knit tee, round or V neck, no buttons |
| TOPS | everything else on the upper body: tank, crop top, cami, bodysuit, wrap / peplum top, blouse without a button front |
| SWEATSHIRTS | thick knit with ribbed cuffs, crewneck or zip-up |

## Grouped score (in the notebook export)

Garment F1 is reported twice: **strict** (exact families) and **grouped**, where look-alike families count as one
(`FAMILY_GROUPS` in `draft.py`): TOPS/SHIRTS/T-SHIRTS · all footwear · BLAZERS/JACKETS · PANTS/JEANS. The gap between
the two shows how much of the error is only a boundary question. The benchmark should report both too.

## Questions for Henrique (add to the review package)

- "Relevant garments": every garment visible on the main subject (image-prompt reading), or only garments relevant
  to what the video is about (e.g. a jewellery haul should not count her pyjamas)?
- Items only glimpsed in passing in a video (rule 1): skip them?
- Comparison videos ("Wearing vs Styling" (one look crossed out, one ticked), before / after, dupe vs original): tag every outfit shown, or only
  the recommended one? Would a per-item "recommended / bad example" field be useful for the trend analysis?
- Commentary videos: should the commentator overlay ever count? And are photos / runway clips shown in the video
  (green-screen backgrounds) content to tag, despite the "photo of a reproduction" rule?
- Red-carpet / street-style interviews: should the interviewer's look count when they are fully in the shot
  (labelling rule 6b says yes), or only the guest's?
- Grouping items per outfit in videos (case 3): useful for the trend analysis? Would you want outfits in the ground
  truth, or is a per-clip list of garments enough?
- Look-alike families (TOPS / SHIRTS / T-SHIRTS, the footwear families, BLAZERS / JACKETS, PANTS / JEANS): does
  Inditex treat them as strictly different, or is a near miss acceptable? Is there a definition of each?
