"""Offline text-to-Desmos evaluation. Run `python -m training.eval --help`.

Keep key.json private. Give each reviewer only review/ and have them complete
subjects.jsonl without seeing prompts. Collect those sheets before running
reveal and giving each reviewer their own detail sheet. Mark validity by
whether a drawing rendered, not whether it followed the prompt. Choose the
closest match to the original first-look subject label, or \"unknown\"; do not
guess again after seeing the prompt. Words on the canvas never count as a
drawing of the subject. Mark each detail true only if it is visibly present.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROMPTS = Path(__file__).with_name("eval_prompts.jsonl")
CHECKS = ("objects", "attributes", "relationships", "edges", "colors")
CATEGORIES = ("objects", "compositions", "characters", "scenes")
SPLITS = ("dev", "calibration", "final")
Row = dict[str, Any]


def read_rows(path: Path) -> list[Row]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        rows.append(row)
    return rows


def write_rows(path: Path, rows: list[Row]) -> None:
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _index(rows: list[Row], *fields: str) -> dict[tuple[str, ...], Row]:
    result = {}
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        if any(not isinstance(value, str) or not value.strip() for value in key):
            raise ValueError(f"expected nonempty {', '.join(fields)}")
        if key in result:
            raise ValueError(f"duplicate {', '.join(fields)}: {key}")
        result[key] = row
    return result


def prompts_for(split: str) -> list[Row]:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    return [row for row in read_rows(PROMPTS) if row["split"] == split]


def _png(path: Path) -> np.ndarray | None:
    # Decode only PNGs and rewrite their pixels to remove filenames and metadata.
    if not path.is_file():
        return None
    with path.open("rb") as file:
        if file.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        # Judge what is visible on white, including fully transparent drawings.
        ink = image[:, :, :3].astype(np.uint16)
        alpha = image[:, :, 3:].astype(np.uint16)
        image = ((ink * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)
    return image if np.any(image != image[0, 0]) else None


def prepare(split: str, models: list[str], manifest: Path, output: Path, *, seed: int | None = None) -> Path:
    """Manifest JSONL rows: model, prompt_id, image (relative to manifest), optional valid=false.

    Omit rows for missing attempts. Use one declared model label per run (include
    the seed policy in that label if needed). For calibration declare one
    run label and fill its twelve slots with the mixed reference/teacher images.
    No attempt is selected by quality.
    """
    prompts = prompts_for(split)
    if not models or len(models) != len(set(models)) or any(not model.strip() for model in models):
        raise ValueError("declare distinct nonempty model/run labels")
    results = _index(read_rows(manifest), "model", "prompt_id")
    expected = [(model, prompt["id"]) for model in models for prompt in prompts]
    if extra := results.keys() - set(expected):
        raise ValueError(f"unexpected model or prompt: {sorted(extra)}")
    for row in results.values():
        if type(row.get("valid", True)) is not bool:
            raise ValueError("manifest valid must be boolean")
        if "image" in row and not isinstance(row["image"], str):
            raise ValueError("manifest image must be a path string")
    random.Random(seed).shuffle(expected)
    review = output / "review"
    review.mkdir(parents=True)
    samples, subjects = [], []
    for n, (model, prompt_id) in enumerate(expected, 1):
        label = f"{n:03d}"
        result = results.get((model, prompt_id))
        path = result.get("image") if result is not None else None
        status = "missing"
        if result is not None:
            image = _png(manifest.parent / path) if path and result.get("valid", True) else None
            status = "invalid"
            if image is not None:
                name = f"{label}.png"
                if not cv2.imwrite(str(review / name), image):
                    raise OSError(f"could not write {review / name}")
                subjects.append({"label": label, "image": name, "valid": None, "subject_label": ""})
                status = "ready"
        samples.append({"label": label, "model": model, "prompt_id": prompt_id, "status": status, "source": path})
    write_rows(review / "subjects.jsonl", subjects)
    key = output / "key.json"
    # Snapshot the rubric in the private key so packets cannot silently change after review.
    with key.open("x", encoding="utf-8") as file:
        json.dump({"split": split, "prompts": prompts, "samples": samples}, file, ensure_ascii=False)
    return key


def _subjects(key: Row, subjects: Path) -> dict[tuple[str, ...], Row]:
    rows = _index(read_rows(subjects), "label")
    ready = {(sample["label"],) for sample in key["samples"] if sample["status"] == "ready"}
    if extra := rows.keys() - ready:
        raise ValueError(f"unexpected subject labels: {sorted(extra)}")
    for row in rows.values():
        if type(row.get("valid")) is not bool or not isinstance(row.get("subject_label"), str):
            raise ValueError("subject sheet requires boolean valid and text subject_label (use 'unknown' if unsure)")
        if row["valid"] and not row["subject_label"].strip():
            raise ValueError("valid drawing requires a first-look subject label")
    return rows


def reveal(key_path: Path, subjects: Path, output: Path) -> None:
    """Reveal prompts only after collecting first-look labels; complete choice and all check responses."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    first = _subjects(key, subjects)
    prompts = _index(key["prompts"], "id")
    rows = []
    for sample in key["samples"]:
        label = sample["label"]
        subject = first.get((label,))
        if not subject or not subject["valid"]:
            continue
        prompt = prompts[(sample["prompt_id"],)]
        choices = [prompt["subject"], *prompt["alternatives"]]
        random.Random(label).shuffle(choices)
        rows.append({
            "label": label,
            "image": f"{label}.png",
            "subject_label": subject["subject_label"],
            "prompt": prompt["prompt"],
            "subject_choices": [*choices, "unknown"],
            "choice": "",
            "checks": {axis: dict.fromkeys(prompt["checklist"].get(axis, [])) for axis in CHECKS},
        })
    write_rows(output, rows)


def _grades(key: Row, subjects: Path, details: Path) -> list[Row]:
    first = _subjects(key, subjects)
    second = _index(read_rows(details), "label")
    if extra := second.keys() - {label for label, row in first.items() if row["valid"]}:
        raise ValueError(f"details without a valid first look: {sorted(extra)}")
    prompts = _index(key["prompts"], "id")
    rows = []
    for sample in key["samples"]:
        label = (sample["label"],)
        subject, detail = first.get(label), second.get(label)
        prompt = prompts[(sample["prompt_id"],)]
        valid = bool(subject and subject["valid"])
        choice = None
        if detail is not None:
            choice = detail.get("choice")
            if choice not in [prompt["subject"], *prompt["alternatives"], "unknown"]:
                raise ValueError(f"use a listed subject choice for {label[0]}")
            if detail.get("subject_label") != subject["subject_label"]:
                raise ValueError(f"first-look subject label changed for {label[0]}")
            checks = detail.get("checks")
            if not isinstance(checks, dict) or checks.keys() != set(CHECKS):
                raise ValueError(f"expected all check groups for {label[0]}")
            for axis, answers in checks.items():
                if (not isinstance(answers, dict) or answers.keys() != set(prompt["checklist"].get(axis, []))
                        or any(type(answer) is not bool for answer in answers.values())):
                    raise ValueError(f"answer every {axis} check for {label[0]} with a boolean")
        else:
            checks = {axis: dict.fromkeys(prompt["checklist"].get(axis, []), False) for axis in CHECKS}
        recognized = valid and choice == prompt["subject"]
        detailed = detail is not None and all(answer for answers in checks.values() for answer in answers.values())
        status = sample["status"]
        if status == "ready":
            status = ("unreviewed" if not subject or (valid and not detail) else "reviewed" if valid else "invalid")
        rows.append({
            "label": label[0], "model": sample["model"], "prompt_id": prompt["id"],
            "status": status, "valid": valid, "recognized": recognized, "detailed": detailed,
            "both": recognized and detailed,
            "subject_label": subject["subject_label"] if subject else None,
            "choice": choice, "expected_subject": prompt["subject"], "checks": checks,
            "category": prompt["category"], "identity": prompt.get("identity"), "mode": prompt.get("mode"),
            "pair": prompt.get("pair"), "pair_axis": prompt.get("pair_axis"),
        })
    return rows


def _summary(rows: list[Row]) -> Row:
    return {"total": len(rows), **{metric: sum(row[metric] for row in rows)
                                  for metric in ("valid", "recognized", "detailed", "both")},
            "statuses": dict(Counter(row["status"] for row in rows))}


def score(key_path: Path, subjects: Path, details: Path) -> Row:
    """Score every declared slot; invalid, empty, missing, or unreviewed attempts cannot earn credit."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    rows = _grades(key, subjects, details)
    models = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        batch = [row for row in rows if row["model"] == model]
        pairs = {}
        for row in batch:
            if row["pair"]:
                pairs.setdefault(row["pair"], []).append(row)
        pair_info = [
            {"pair": pair, "axis": members[0]["pair_axis"], "passed": len(members) == 2 and all(
                row["recognized"] and all(row["checks"][row["pair_axis"]].values()) for row in members
            )} for pair, members in pairs.items()
        ]
        models[model] = {
            **_summary(batch),
            "categories": {category: _summary([row for row in batch if row["category"] == category])
                           for category in CATEGORIES},
            "identity_modes": {mode: _summary([row for row in batch if row["mode"] == mode])
                               for mode in ("description", "name")},
            "minimal_pairs": {"total": len(pair_info), "passed": sum(pair["passed"] for pair in pair_info),
                              "pairs": pair_info},
        }
    return {"split": key["split"], "models": models, "samples": rows}


def calibrate(key_path: Path, first_a: Path, detail_a: Path, first_b: Path, detail_b: Path) -> Row:
    """Compare two reviewers on all 12 calibration examples, never treating incomplete review as agreement."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    left, right = _grades(key, first_a, detail_a), _grades(key, first_b, detail_b)
    if (key["split"] != "calibration" or len(left) != 12 or len({row["prompt_id"] for row in left}) != 12
            or any(row["status"] not in ("reviewed", "invalid") for row in left + right)
            or any(sample["status"] != "ready" for sample in key["samples"])):
        raise ValueError("calibration requires two complete reviews of 12 drawn examples, one per prompt")
    validity, rubric = [], []
    for a, b in zip(left, right, strict=True):
        if a["valid"] != b["valid"]:
            validity.append(a["label"])
        elif a["valid"] and (a["choice"] != b["choice"] or a["checks"] != b["checks"]):
            rubric.append(a["label"])
    return {"total": 12, "validity_disagreements": validity, "rubric_disagreements": rubric,
            "revise_rubric": len(rubric) > 2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    packet = commands.add_parser("packet", help="make shuffled, anonymous PNGs and a first-look sheet")
    packet.add_argument("split", choices=SPLITS)
    packet.add_argument("manifest", type=Path)
    packet.add_argument("output", type=Path)
    packet.add_argument("--model", action="append", required=True)
    packet.add_argument("--seed", type=int, help="optional reproducible shuffle seed, not the model's generation seed")
    for name, description in (
        ("reveal", "make the prompt/detail sheet after first-look labels are collected"),
        ("score", "score every declared drawing slot for one reviewer"),
        ("calibrate", "check two complete calibration reviews against the disagreement gate"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("key", type=Path)
        command.add_argument("subjects", type=Path)
        command.add_argument("details", type=Path)
        if name == "calibrate":
            command.add_argument("other_subjects", type=Path)
            command.add_argument("other_details", type=Path)
    try:
        args = parser.parse_args()
        if args.command == "packet":
            print(prepare(args.split, args.model, args.manifest, args.output, seed=args.seed))
        elif args.command == "reveal":
            reveal(args.key, args.subjects, args.details)
        elif args.command == "score":
            print(json.dumps(score(args.key, args.subjects, args.details), indent=2))
        else:
            result = calibrate(args.key, args.subjects, args.details, args.other_subjects, args.other_details)
            print(json.dumps(result, indent=2))
            if result["revise_rubric"]:
                raise SystemExit(1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
