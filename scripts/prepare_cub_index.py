#!/usr/bin/env python3
"""Build manifest.jsonl and train/test split files for CUB caption experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CUB_REQUIRED = (
    "images.txt",
    "image_class_labels.txt",
    "train_test_split.txt",
)


def validate_inputs(cub_root: Path, captions: Path, out_root: Path) -> None:
    if "path/to" in str(cub_root).replace("\\", "/"):
        print(
            "Error: --cub-root still looks like the README placeholder (/path/to/...).\n"
            "Use the folder that contains CUB_200_2011/images.txt after you unzip the dataset.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not cub_root.is_dir():
        print(f"Error: --cub-root is not a directory: {cub_root.resolve()}", file=sys.stderr)
        sys.exit(1)
    missing = [name for name in CUB_REQUIRED if not (cub_root / name).is_file()]
    if missing:
        print(
            f"Error: {cub_root.resolve()} is missing Caltech CUB metadata: {', '.join(missing)}.\n"
            "Expected layout after unzip:\n"
            "  CUB_200_2011/\n"
            "    images/\n"
            "    images.txt\n"
            "    image_class_labels.txt\n"
            "    train_test_split.txt\n"
            "Download: https://www.vision.caltech.edu/datasets/cub_200_2011/",
            file=sys.stderr,
        )
        sys.exit(1)
    if not captions.is_file():
        print(
            f"Error: --captions file not found: {captions.resolve()}\n"
            "Provide a TSV with one caption per line: <image_stem>\\t<caption text>\n"
            "image_stem must match the filename without extension in images.txt "
            "(e.g. Black_Footed_Albatross_0001_796111).",
            file=sys.stderr,
        )
        sys.exit(1)
    out_root.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cub-root",
        type=Path,
        required=True,
        help="Path to CUB_200_2011 root (contains images.txt, image_class_labels.txt, ...).",
    )
    p.add_argument(
        "--captions",
        type=Path,
        required=True,
        help="Text file with lines: <image_id>\\t<caption> (multiple lines per image).",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Destination dataset root (splits/ + manifest.jsonl).",
    )
    p.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Optional train/test split (image file name per line, prefix train_ or test_).",
    )
    return p.parse_args()


def read_cub_images(cub_root: Path) -> dict[str, tuple[int, str]]:
    """Map image_id (no ext) -> (class_id, relative image path)."""
    id_to_file: dict[int, str] = {}
    with (cub_root / "images.txt").open("r", encoding="utf-8") as f:
        for line in f:
            img_id, rel = line.strip().split(None, 1)
            id_to_file[int(img_id)] = rel

    id_to_class: dict[int, int] = {}
    with (cub_root / "image_class_labels.txt").open("r", encoding="utf-8") as f:
        for line in f:
            img_id, cls = line.strip().split()
            id_to_class[int(img_id)] = int(cls)

    out: dict[str, tuple[int, str]] = {}
    for img_id, rel in id_to_file.items():
        stem = Path(rel).stem
        out[stem] = (id_to_class[img_id], rel)
    return out


def default_split_from_cub(cub_root: Path) -> tuple[set[str], set[str]]:
    """Use CUB official is_training_image flag (classification split metadata)."""
    id_to_file: dict[int, str] = {}
    with (cub_root / "images.txt").open("r", encoding="utf-8") as f:
        for line in f:
            img_id, rel = line.strip().split(None, 1)
            id_to_file[int(img_id)] = rel

    train_ids: set[str] = set()
    test_ids: set[str] = set()
    with (cub_root / "train_test_split.txt").open("r", encoding="utf-8") as f:
        for line in f:
            img_id, is_train = line.strip().split()
            rel = id_to_file[int(img_id)]
            stem = Path(rel).stem
            if int(is_train) == 1:
                train_ids.add(stem)
            else:
                test_ids.add(stem)
    return train_ids, test_ids


def main() -> None:
    args = parse_args()
    validate_inputs(args.cub_root, args.captions, args.out_root)
    meta = read_cub_images(args.cub_root)

    if args.split_file is not None:
        train_ids, test_ids = set(), set()
        with args.split_file.open("r", encoding="utf-8") as f:
            for line in f:
                name = line.strip()
                if name.startswith("train_"):
                    train_ids.add(name.replace("train_", "", 1))
                elif name.startswith("test_"):
                    test_ids.add(name.replace("test_", "", 1))
    else:
        train_ids, test_ids = default_split_from_cub(args.cub_root)

    args.out_root.mkdir(parents=True, exist_ok=True)
    splits = args.out_root / "splits"
    splits.mkdir(exist_ok=True)
    (splits / "train_images.txt").write_text("\n".join(sorted(train_ids)) + "\n", encoding="utf-8")
    (splits / "test_images.txt").write_text("\n".join(sorted(test_ids)) + "\n", encoding="utf-8")

    manifest = args.out_root / "manifest.jsonl"
    caption_counts: dict[str, int] = {}
    n_written = 0
    with args.captions.open("r", encoding="utf-8") as src, manifest.open("w", encoding="utf-8") as dst:
        for line in src:
            if "\t" not in line:
                continue
            image_id, caption = line.rstrip("\n").split("\t", 1)
            if image_id not in meta:
                continue
            class_id, rel = meta[image_id]
            idx = caption_counts.get(image_id, 0)
            caption_counts[image_id] = idx + 1
            split = "train" if image_id in train_ids else "test"
            rec = {
                "image_id": image_id,
                "image_path": str(Path("images") / rel),
                "class_id": class_id,
                "split": split,
                "caption_index": idx,
                "caption": caption,
            }
            dst.write(json.dumps(rec) + "\n")
            n_written += 1

    print(f"Wrote manifest to {manifest} ({n_written} captions)")
    print(f"Train images: {len(train_ids)} | Test images: {len(test_ids)}")
    if n_written == 0:
        print(
            "Warning: no captions were written. Check that caption image_id keys match CUB stems "
            "in images.txt and that lines use TAB separation.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
