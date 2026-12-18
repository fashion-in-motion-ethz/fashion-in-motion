"""Tagger parsing and the tag stage with a fake tagger - no network.  Run: python -m pytest tests -q"""
import json

from pipeline.common import Run
from pipeline.stages import s11_tag
from pipeline.tagger import NullTagger, build_prompt, make_tagger, parse_tags

ATTRS = ["garment_type", "colour"]


def test_parse_clean_reply():
    out = parse_tags('{"garment_type": {"value": "T-Shirt", "confidence": 0.9}, '
                     '"colour": {"value": null, "confidence": 0.7}}', ATTRS)
    assert out == {"garment_type": ("t-shirt", 0.9), "colour": (None, 0.0)}


def test_parse_fenced_and_garbage():
    assert parse_tags('```json\n{"colour": {"value": "navy", "confidence": 2}}\n```', ATTRS)["colour"] == ("navy", 1.0)
    assert parse_tags("not json", ATTRS) == {"garment_type": (None, 0.0), "colour": (None, 0.0)}


def test_prompt_lists_attributes():
    assert "garment_type, colour" in build_prompt(ATTRS, "top")


def test_tag_stage_with_fake_tagger(tmp_path, monkeypatch):
    run = Run(tmp_path)
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops/a_person.jpg").write_bytes(b"x")
    run.write("manifest.json", {"video": "v.mp4", "strategy": "coverage", "items": [
        {"scene": 0, "track": 1, "frame_idx": 5, "t": 0.5, "images": {"person": "crops/a_person.jpg"}}]})

    class Fake(NullTagger):
        def tag(self, image_path, region="person"):
            return {"colour": ("navy", 0.8)}

    monkeypatch.setattr(s11_tag, "make_tagger", lambda cfg: Fake())
    cfg = {"tag": {"backend": "fake", "regions": ["person", "top"]}}
    summary = s11_tag.run(run, cfg)
    assert summary == {"items": 1, "images_tagged": 1}
    assert run.read("tags.json")["items"][0]["tags"] == {"person": {"colour": ["navy", 0.8]}}


def test_null_backend():
    assert isinstance(make_tagger({"tag": {"backend": "null"}}), NullTagger)
