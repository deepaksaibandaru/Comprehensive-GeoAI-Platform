"""clean_dataset.py - Remove empty-mask and unpaired chips from Braein.ai label datasets.

Usage (after `git pull`):
    python clean_dataset.py                  # auto-cleans all label datasets under labels/
    python clean_dataset.py --label wb_0412  # clean only a specific label
    python clean_dataset.py --keep-neg-ratio 0.1
    python clean_dataset.py --dry-run
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def _list_chip_files(folder: Path) -> dict:
    """Return {stem: Path} for valid chip images/masks in folder."""
    if not folder.is_dir():
        return {}
    out = {}
    for entry in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
        if not entry.is_file():
            continue
        low = entry.name.lower()
        if not low.endswith(IMAGE_EXTS):
            continue
        if low.endswith(("_vis.png", "_ov.png", "_ids.png")):
            continue
        out[entry.stem] = entry
    return out


def _mask_fg_pixels(mask_path: Path) -> int:
    try:
        with Image.open(mask_path) as im:
            arr = np.asarray(im.convert("L"))
        if arr.size == 0:
            return 0
        # Handles both binary (0/255) and class-index (0/1/2...) masks
        thresh = 0 if int(arr.max()) <= 32 else 127
        return int(np.count_nonzero(arr > thresh))
    except Exception:
        return 0


def _remove_file(path: Path, dry_run: bool) -> int:
    if not path.exists():
        return 0
    if not dry_run:
        path.unlink(missing_ok=True)
    return 1


def _remove_dir(path: Path, dry_run: bool) -> int:
    if not path.is_dir():
        return 0
    if not dry_run:
        shutil.rmtree(path, ignore_errors=True)
    return 1


def _remove_split_sidecars(split_dir: Path, stem: str, dry_run: bool) -> None:
    _remove_file(split_dir / "masks_vis" / f"{stem}_vis.png", dry_run)
    _remove_file(split_dir / "masks_overlay" / f"{stem}_ov.png", dry_run)
    _remove_file(split_dir / "class_labels" / f"{stem}.json", dry_run)
    _remove_file(split_dir / "yolo_labels" / f"{stem}.txt", dry_run)
    _remove_file(split_dir / "instance_targets" / f"{stem}.json", dry_run)
    _remove_file(split_dir / "detection_targets" / f"{stem}.json", dry_run)
    _remove_dir(split_dir / "instance_masks" / stem, dry_run)


def _clean_pair_folder(
    images_dir: Path,
    masks_dir: Path,
    *,
    keep_neg_ratio: float,
    min_fg_pixels: int,
    allowed_stems: set | None,
    dry_run: bool,
    split_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    imgs = _list_chip_files(images_dir)
    msks = _list_chip_files(masks_dir)
    all_stems = sorted(set(imgs) | set(msks))

    unpaired_removed = 0
    empty_removed = 0
    sync_removed = 0
    kept_pos = 0
    neg_candidates = []

    for stem in all_stems:
        img_p = imgs.get(stem)
        msk_p = msks.get(stem)

        if img_p is None or msk_p is None:
            if img_p is not None:
                unpaired_removed += _remove_file(img_p, dry_run)
            if msk_p is not None:
                unpaired_removed += _remove_file(msk_p, dry_run)
            if split_dir is not None:
                _remove_split_sidecars(split_dir, stem, dry_run)
            continue

        if allowed_stems is not None and stem not in allowed_stems:
            sync_removed += _remove_file(img_p, dry_run)
            _remove_file(msk_p, dry_run)
            if split_dir is not None:
                _remove_split_sidecars(split_dir, stem, dry_run)
            continue

        fg = _mask_fg_pixels(msk_p)
        if fg < min_fg_pixels:
            neg_candidates.append((stem, img_p, msk_p))
        else:
            kept_pos += 1

    keep_neg_n = int(round(kept_pos * max(0.0, keep_neg_ratio)))
    if keep_neg_n >= len(neg_candidates):
        kept_neg = len(neg_candidates)
        to_delete = []
    else:
        rng = random.Random(seed)
        shuffled = list(neg_candidates)
        rng.shuffle(shuffled)
        kept_neg = keep_neg_n
        to_delete = shuffled[keep_neg_n:]

    for stem, img_p, msk_p in to_delete:
        empty_removed += _remove_file(img_p, dry_run)
        _remove_file(msk_p, dry_run)
        if split_dir is not None:
            _remove_split_sidecars(split_dir, stem, dry_run)

    return {
        "kept_pos": kept_pos,
        "kept_neg": kept_neg,
        "kept_total": kept_pos + kept_neg,
        "unpaired_removed": unpaired_removed,
        "empty_removed": empty_removed,
        "sync_removed": sync_removed,
    }


def _update_dataset_metadata(dataset_dir: Path, split_stats: dict, dry_run: bool) -> None:
    if dry_run:
        return
    total = sum(v["kept_total"] for v in split_stats.values())
    meta_path = dataset_dir / "metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["total_chips"] = total
            ss = meta.setdefault("split_stats", {})
            for s, st in split_stats.items():
                entry = ss.setdefault(s, {})
                entry["total"] = st["kept_total"]
                entry["positive"] = st["kept_pos"]
                entry["negative"] = st["kept_neg"]
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            pass

    manifest_path = dataset_dir / "target_manifest.json"
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            splits = man.setdefault("splits", {})
            for s, st in split_stats.items():
                if s in splits:
                    splits[s]["image_count"] = st["kept_total"]
                    splits[s]["positive_count"] = st["kept_pos"]
            manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        except Exception:
            pass


def _update_projects_chip_count(projects_file: Path, label_name: str, total_chips: int, dry_run: bool) -> list:
    if dry_run or not projects_file.is_file():
        return []
    safe_lbl = label_name.lower().replace(" ", "_")
    target_ds = f"labels/{safe_lbl}/dataset"
    updated_names = []
    try:
        projects = json.loads(projects_file.read_text(encoding="utf-8"))
        changed = False
        for proj in projects:
            ds_dir = str(proj.get("dataset_dir") or "").replace("\\", "/").strip().lower()
            labels_list = [str(x).lower().replace(" ", "_") for x in (proj.get("labels") or [])]
            if ds_dir.endswith(target_ds) or safe_lbl in labels_list:
                proj["chips_count"] = int(total_chips)
                changed = True
                updated_names.append(proj.get("name") or proj.get("id") or safe_lbl)
        if changed:
            projects_file.write_text(json.dumps(projects, indent=2), encoding="utf-8")
    except Exception:
        pass
    return updated_names


def clean_label_dataset(
    label_dir: Path,
    *,
    keep_neg_ratio: float = 0.0,
    min_fg_pixels: int = 1,
    dry_run: bool = False,
    projects_file: Path | None = None,
) -> dict:
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    chips_img = label_dir / "chips" / "images"
    chips_msk = label_dir / "chips" / "masks"
    chips_summary = None
    allowed_stems = None

    if chips_img.is_dir() and chips_msk.is_dir():
        # If user manually deleted files in chips/images or chips/masks, sync that filter into dataset splits too
        chips_summary = _clean_pair_folder(
            chips_img,
            chips_msk,
            keep_neg_ratio=keep_neg_ratio,
            min_fg_pixels=min_fg_pixels,
            allowed_stems=None,
            dry_run=dry_run,
        )
        # Recompute surviving stems (accounting for dry_run where files weren't actually unlinked)
        if not dry_run:
            allowed_stems = set(_list_chip_files(chips_img)) & set(_list_chip_files(chips_msk))

    dataset_dir = label_dir / "dataset"
    split_summaries = {}
    for split in ("train", "val", "test"):
        sp_dir = dataset_dir / split
        if not (sp_dir / "images").is_dir() and not (sp_dir / "masks").is_dir():
            continue
        split_summaries[split] = _clean_pair_folder(
            sp_dir / "images",
            sp_dir / "masks",
            keep_neg_ratio=keep_neg_ratio,
            min_fg_pixels=min_fg_pixels,
            allowed_stems=allowed_stems,
            dry_run=dry_run,
            split_dir=sp_dir,
        )

    if split_summaries:
        _update_dataset_metadata(dataset_dir, split_summaries, dry_run=dry_run)

    total_chips = sum(v["kept_total"] for v in split_summaries.values()) if split_summaries else (
        chips_summary["kept_total"] if chips_summary else 0
    )
    if projects_file is None:
        projects_file = label_dir.parent.parent / "projects" / "projects.json"
    updated_projects = _update_projects_chip_count(projects_file, label_dir.name, total_chips, dry_run=dry_run)

    return {"chips": chips_summary, "splits": split_summaries, "total_chips": total_chips, "updated_projects": updated_projects}


def _discover_label_dirs(labels_root: Path) -> list:
    """Return sorted label folders under labels/ that contain chips/ or dataset/."""
    if not labels_root.is_dir():
        return []
    found = []
    for entry in sorted(labels_root.iterdir(), key=lambda p: p.name.casefold()):
        if not entry.is_dir():
            continue
        if (entry / "chips").is_dir() or (entry / "dataset").is_dir():
            found.append(entry)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean empty-mask and unpaired chips for label datasets.")
    parser.add_argument(
        "--label",
        default=None,
        help="Optional label folder name under labels/ (default: auto-detect and clean all labels under labels/)",
    )
    parser.add_argument(
        "--keep-neg-ratio",
        type=float,
        default=0.0,
        help="Optional ratio of empty-mask chips to retain relative to positive chips (default: 0.0 = remove all empty)",
    )
    parser.add_argument(
        "--min-fg-pixels",
        type=int,
        default=1,
        help="Minimum foreground pixels required in mask to keep a chip (default: 1)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview deletions without removing any files")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    labels_root = repo_root / "labels"
    projects_file = repo_root / "projects" / "projects.json"

    if args.label:
        target_dirs = [labels_root / args.label.lower().replace(" ", "_")]
    else:
        target_dirs = _discover_label_dirs(labels_root)
        if not target_dirs:
            print(f"No label datasets with chips/ or dataset/ found under: {labels_root}")
            return

    mode_tag = "[DRY RUN] " if args.dry_run else ""
    for label_dir in target_dirs:
        print(f"{mode_tag}Cleaning label dataset: {label_dir}")
        res = clean_label_dataset(
            label_dir,
            keep_neg_ratio=args.keep_neg_ratio,
            min_fg_pixels=args.min_fg_pixels,
            dry_run=args.dry_run,
            projects_file=projects_file,
        )

        if res["chips"]:
            c = res["chips"]
            print(
                f"  chips/   -> kept={c['kept_total']} (pos={c['kept_pos']}, neg={c['kept_neg']}), "
                f"removed unpaired={c['unpaired_removed']}, empty_mask={c['empty_removed']}"
            )
        for split, st in res["splits"].items():
            print(
                f"  {split:<7s}  -> kept={st['kept_total']} (pos={st['kept_pos']}, neg={st['kept_neg']}), "
                f"removed unpaired={st['unpaired_removed']}, empty_mask={st['empty_removed']}, synced={st['sync_removed']}"
            )
        if res["updated_projects"]:
            print(f"  projects.json -> updated chips_count={res['total_chips']} for {res['updated_projects']}")
    print(f"{mode_tag}Done.")


if __name__ == "__main__":
    main()

