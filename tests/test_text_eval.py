import json
from collections import Counter, defaultdict

import cv2
import numpy as np
import pytest

from training import eval as text_eval


def test_frozen_prompt_splits_and_rubrics():
    prompts = {split: text_eval.prompts_for(split) for split in text_eval.SPLITS}
    assert {split: len(rows) for split, rows in prompts.items()} == {"dev": 12, "calibration": 12, "final": 48}
    assert Counter(row["category"] for row in prompts["final"]) == dict.fromkeys(text_eval.CATEGORIES, 12)
    rows = [row for split in prompts.values() for row in split]
    assert len({row["id"] for row in rows}) == len({row["prompt"].casefold() for row in rows}) == len(rows)
    assert sum(len(row.get("legacy_attempts", [])) for row in prompts["calibration"]) == 12
    combinations, pairs, identities = defaultdict(set), defaultdict(list), defaultdict(list)
    for row in rows:
        combinations[row["combination"]].add(row["split"])
        assert len({row["subject"], *row["alternatives"]}) >= 3
        assert row["checklist"]["objects"] and row["checklist"]["edges"]
        assert row["checklist"].keys() <= set(text_eval.CHECKS)
        if row.get("pair"):
            pairs[row["pair"]].append(row)
        if row.get("identity"):
            identities[row["identity"]].append(row)
    assert all(len(splits) == 1 for splits in combinations.values())
    assert Counter(group[0]["split"] for group in pairs.values()) == {"dev": 6, "final": 6}
    for a, b in pairs.values():
        axis = a["pair_axis"]
        assert axis == b["pair_axis"] and axis in ("colors", "relationships")
        assert a["combination"] == b["combination"] and a["split"] == b["split"]
        assert {key for key in text_eval.CHECKS if a["checklist"].get(key) != b["checklist"].get(key)} == {axis}
    assert len(identities) >= 2
    for group in identities.values():
        assert {row["mode"] for row in group} == {"description", "name"}
        for row in group:
            assert row["split"] == "final"
            assert (row["subject"].casefold() in row["prompt"].casefold()) == (row["mode"] == "name")


def _prepare(tmp_path, split, images, models):
    manifest = tmp_path / "manifest.jsonl"
    text_eval.write_rows(manifest, images)
    return text_eval.prepare(split, models, manifest, tmp_path / "packet", seed=42)


def _ink(tmp_path):
    path = tmp_path / "identifying-render-name.png"
    image = np.full((24, 24, 3), 255, np.uint8)
    image[5:19, 8:16] = (100, 10, 100)
    assert cv2.imwrite(str(path), image)
    return path.name


def _subjects(key, path, labels):
    first = text_eval.read_rows(key.parent / "review" / "subjects.jsonl")
    assert len(first) == len(labels)
    for row, subject in zip(first, labels, strict=True):
        row.update(valid=True, subject_label=subject)
    text_eval.write_rows(path, first)


def _fill_details(source, path, choices):
    rows = text_eval.read_rows(source)
    for row in rows:
        row["choice"] = choices[row["prompt"]]
        for group in row["checks"].values():
            for check in group:
                group[check] = True
    text_eval.write_rows(path, rows)
    return rows


def test_blind_packet_and_scoring_keep_missing_and_invalid_slots(tmp_path):
    ink = _ink(tmp_path)
    blank = tmp_path / "blank.png"
    corrupt = tmp_path / "corrupt.png"
    assert cv2.imwrite(str(blank), np.full((24, 24), 255, np.uint8))
    corrupt.write_bytes(b"not a png")
    hidden = tmp_path / "hidden.png"
    invisible = np.zeros((24, 24, 4), np.uint8)
    invisible[5:19, 8:16, :3] = 255
    assert cv2.imwrite(str(hidden), invisible)
    entries = [
        {"model": "private-baseline", "prompt_id": prompt, "image": file, **extra}
        for prompt, file, extra in [
            ("f-p01", ink, {}), ("f-p02", ink, {}), ("f-c03", ink, {}), ("f-c04", ink, {}),
            ("f-o01", blank.name, {}), ("f-o02", corrupt.name, {}), ("f-o03", ink, {"valid": False}),
            ("f-o04", hidden.name, {}),
        ]
    ]
    key = _prepare(tmp_path, "final", entries, ["private-baseline", "private-challenger"])
    review = key.parent / "review"
    assert len(list(review.glob("*.png"))) == 4
    first = review / "subjects.jsonl"
    assert not any(word in first.read_text() for word in ("private-", "identifying-", "padlock", "prompt"))
    assert not (review / key.name).exists()
    # The two helpers stand in for the reviewers' inputs, not a system that judges drawings.
    subjects, reveal, details = (tmp_path / n for n in ("subjects.jsonl", "reveal.jsonl", "details.jsonl"))
    private = {sample["label"]: sample["prompt_id"] for sample in json.loads(key.read_text())["samples"]}
    labels = {"f-p01": "padlock and keys", "f-p02": "padlock and keys", "f-c03": "Pinocchio", "f-c04": "Punch"}
    _subjects(key, subjects, [labels[private[row["label"]]] for row in text_eval.read_rows(first)])
    text_eval.reveal(key, subjects, reveal)
    prompts = {row["id"]: row for row in text_eval.prompts_for("final")}
    choices = {prompts[p]["prompt"]: prompts[p]["subject"] for p in labels}
    choices[prompts["f-c04"]["prompt"]] = "Punch the puppet"
    rows = _fill_details(reveal, details, choices)
    for row in rows:
        if row["prompt"] == prompts["f-p02"]["prompt"]:
            (check,) = row["checks"]["relationships"]
            row["checks"]["relationships"][check] = False  # the positions are reversed
    reversed_details = tmp_path / "reversed.jsonl"
    text_eval.write_rows(reversed_details, rows)
    before = text_eval.score(key, subjects, details)["models"]["private-baseline"]
    report = text_eval.score(key, subjects, reversed_details)
    model = report["models"]["private-baseline"]
    assert model["total"] == report["models"]["private-challenger"]["total"] == 48
    assert model["statuses"] == {"missing": 40, "invalid": 4, "reviewed": 4}
    assert (model["valid"], model["recognized"], model["detailed"], model["both"]) == (4, 3, 3, 2)
    assert model["categories"]["compositions"]["total"] == 12
    assert model["minimal_pairs"]["total"] == 6
    assert before["minimal_pairs"]["passed"] == 1
    assert model["minimal_pairs"]["passed"] == 0
    assert model["identity_modes"]["description"]["recognized"] == 1
    assert model["identity_modes"]["name"]["recognized"] == 0
    miss = next(row for row in report["samples"] if row["model"] == "private-baseline" and row["mode"] == "name"
                and row["status"] == "reviewed")
    assert (miss["choice"], miss["expected_subject"]) == ("Punch the puppet", "Pinocchio")


def test_calibration_requires_complete_reviews_and_flags_third_disagreement(tmp_path):
    ink = _ink(tmp_path)
    prompts = text_eval.prompts_for("calibration")
    key = _prepare(tmp_path, "calibration", [
        {"model": "mixed local samples", "prompt_id": row["id"], "image": ink} for row in prompts
    ], ["mixed local samples"])
    subjects, reveal, details = (tmp_path / n for n in ("subjects.jsonl", "reveal.jsonl", "details.jsonl"))
    _subjects(key, subjects, ["a drawing"] * 12)
    text_eval.reveal(key, subjects, reveal)
    choices = {row["prompt"]: row["subject"] for row in prompts}
    rows = _fill_details(reveal, details, choices)
    other = tmp_path / "other.jsonl"
    for row in rows[:2]:
        row["choice"] = "unknown"
    text_eval.write_rows(other, rows)
    result = text_eval.calibrate(key, subjects, details, subjects, other)
    assert len(result["rubric_disagreements"]) == 2 and not result["revise_rubric"]
    check = next(iter(rows[2]["checks"]["objects"]))
    rows[2]["checks"]["objects"][check] = False
    third = tmp_path / "third.jsonl"
    text_eval.write_rows(third, rows)
    result = text_eval.calibrate(key, subjects, details, subjects, third)
    assert len(result["rubric_disagreements"]) == 3 and result["revise_rubric"]
    missing = tmp_path / "missing.jsonl"
    text_eval.write_rows(missing, rows[1:])
    with pytest.raises(ValueError):
        text_eval.calibrate(key, subjects, details, subjects, missing)
