#!/usr/bin/env python3
"""Build manifest.jsonl from Reed CVPR 2016 CUB captions (local text_c10 tree)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="Folder containing text_c10/, trainclasses.txt, testclasses.txt.",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/cub"),
        help="Output dataset root (manifest.jsonl + splits/).",
    )
    p.add_argument(
        "--emit-captions-tsv",
        type=Path,
        default=None,
        help="Optional path to also write image_id\\tcaption lines.",
    )
    return p.parse_args()


def _class_id(line: str) -> int:
    line = line.strip()
    if not line:
        raise ValueError("empty class line")
    return int(line.split(".", 1)[0])


def load_class_lists(root: Path) -> tuple[set[int], set[int], set[int]]:
    """IDs from Reed CVPR2016 split (numeric; folder spelling may differ)."""
    train = {_class_id(line) for line in (root / "trainclasses.txt").read_text().splitlines() if line.strip()}
    test = {_class_id(line) for line in (root / "testclasses.txt").read_text().splitlines() if line.strip()}
    valids_path = root / "valids.txt"
    valids: set[int] = set()
    if valids_path.is_file():
        valids = {int(line.strip()) for line in valids_path.read_text().splitlines() if line.strip()}
    overlap = (train & test) | (train & valids) | (test & valids)
    if overlap:
        raise ValueError(f"Overlapping class IDs across splits: {overlap}")
    if not train or not test:
        raise ValueError("trainclasses.txt or testclasses.txt is empty")
    return train, test, valids


def class_id_from_dir(dirname: str) -> int:
    prefix = dirname.split(".", 1)[0]
    return int(prefix)


def main() -> None:
    args = parse_args()
    root = args.archive_root.expanduser().resolve()
    text_root = root / "text_c10"
    if not text_root.is_dir():
        print(f"Error: missing {text_root}", file=sys.stderr)
        sys.exit(1)

    train_ids, test_ids, valid_ids = load_class_lists(root)

    args.out_root.mkdir(parents=True, exist_ok=True)
    splits_dir = args.out_root / "splits"
    splits_dir.mkdir(exist_ok=True)

    train_images: set[str] = set()
    test_images: set[str] = set()
    manifest_path = args.out_root / "manifest.jsonl"
    tsv_out = args.emit_captions_tsv.open("w", encoding="utf-8") if args.emit_captions_tsv else None
    n_caps = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for class_dir in sorted(text_root.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            class_id = class_id_from_dir(class_name)
            if class_id in valid_ids:
                continue
            if class_id in train_ids:
                split = "train"
            elif class_id in test_ids:
                split = "test"
            else:
                print(f"Skipping class not in train/test split: {class_name}", file=sys.stderr)
                continue

            for caption_file in sorted(class_dir.glob("*.txt")):
                image_id = caption_file.stem
                lines = [
                    ln.strip()
                    for ln in caption_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if not lines:
                    continue
                rel_image = f"{class_name}/{image_id}.jpg"
                if split == "train":
                    train_images.add(image_id)
                else:
                    test_images.add(image_id)

                for cap_idx, caption in enumerate(lines):
                    rec = {
                        "image_id": image_id,
                        "image_path": str(Path("images") / rel_image),
                        "class_id": class_id,
                        "split": split,
                        "caption_index": cap_idx,
                        "caption": caption,
                    }
                    manifest.write(json.dumps(rec) + "\n")
                    n_caps += 1
                    if tsv_out is not None:
                        tsv_out.write(f"{image_id}\t{caption}\n")

    if tsv_out is not None:
        tsv_out.close()

    (splits_dir / "train_images.txt").write_text(
        "\n".join(sorted(train_images)) + "\n", encoding="utf-8"
    )
    (splits_dir / "test_images.txt").write_text(
        "\n".join(sorted(test_images)) + "\n", encoding="utf-8"
    )

    overlap = train_images & test_images
    if overlap:
        print(f"Error: image IDs in both splits: {list(overlap)[:5]}", file=sys.stderr)
        sys.exit(1)

    print(f"Wrote {manifest_path} ({n_caps} captions)")
    print(f"Train images: {len(train_images)} | Test images: {len(test_images)}")
    print(f"Train classes: {len(train_ids)} | Test classes: {len(test_ids)} | Held-out val: {len(valid_ids)}")


if __name__ == "__main__":
    main()
