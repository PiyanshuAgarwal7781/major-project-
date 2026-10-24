"""
build_three_dataset.py
======================
Builds the pooled folder  data/splitsOfThree/<Class>/  that contains ALL
images from

    AB : your existing merged dataset (data/train; baked-in aug_* copies skipped)
    C  : the newly downloaded Kaggle dataset
         (gunavenkatdoddi/eye-diseases-classification)

Every file is COPIED with a source prefix so names never collide and the
origin stays visible:   AB__<original name>   /   C__<original name>

Nothing in data/train or data/test is modified or deleted.
The script is idempotent: files that already exist are skipped.

Usage:
    python download_3rd_dataset.py      # once: downloads the 3rd dataset to data/3rd_dataset
    python build_three_dataset.py       # mixes AB + 3rd dataset into data/splitsOfThree

--src_c (default data/3rd_dataset) is searched for the four class folders
(cataract, diabetic_retinopathy, glaucoma, normal), so it doesn't matter how
many extra folder levels the download contains.
"""

import argparse
import os
import re
import shutil

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
AUG = re.compile(r"^aug_(clahe|hflip|noise|rotate)_", re.IGNORECASE)

# canonical class name -> accepted folder names (lower-case)
CANDIDATES = {
    "Glaucoma": ["glaucoma"],
    "Cataracts": ["cataracts", "cataract"],
    "Diabetic_Retinopathy": ["diabetic_retinopathy", "diabetic retinopathy"],
    "Normal": ["normal"],
}


def _subdirs(root):
    return {d.lower(): os.path.join(root, d)
            for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}


def resolve_class_dirs(root):
    """Map canonical class names to real folders under `root` (case-insensitive)."""
    present = _subdirs(root)
    out = {}
    for cls, names in CANDIDATES.items():
        for nm in names:
            if nm in present:
                out[cls] = present[nm]
                break
        else:
            raise SystemExit(f"[error] no folder for class {cls!r} under {root} "
                             f"(found: {sorted(present)})")
    return out


def find_class_root(base):
    """Walk `base` and return the first folder that holds all four class folders."""
    for root, _dirs, _files in os.walk(base):
        try:
            return root, resolve_class_dirs(root)
        except SystemExit:
            continue
    raise SystemExit(f"[error] could not find the four class folders "
                     f"(cataract / diabetic_retinopathy / glaucoma / normal) under {base}")


def copy_class(src_dir, dst_dir, prefix):
    copied = skipped_aug = existing = 0
    for fname in sorted(os.listdir(src_dir)):
        if not fname.lower().endswith(IMG_EXT):
            continue
        if AUG.match(fname):
            skipped_aug += 1
            continue
        dst = os.path.join(dst_dir, f"{prefix}__{fname}")
        if os.path.exists(dst):
            existing += 1
            continue
        shutil.copy2(os.path.join(src_dir, fname), dst)
        copied += 1
    return copied, skipped_aug, existing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_ab", default="./data/train", help="existing merged A+B dataset")
    ap.add_argument("--src_c", default="./data/3rd_dataset",
                    help="folder with the 3rd dataset (created by download_3rd_dataset.py)")
    ap.add_argument("--dst", default="./data/splitsOfThree")
    args = ap.parse_args()

    src_ab, dst = os.path.abspath(args.src_ab), os.path.abspath(args.dst)
    src_c = os.path.abspath(args.src_c)
    for a, b in ((src_ab, dst), (src_c, dst)):
        if a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep):
            raise SystemExit(f"[error] folders must not be nested/identical: {a} vs {b}")

    ab_dirs = resolve_class_dirs(src_ab)
    c_root, c_dirs = find_class_root(src_c)
    print(f"[Build] AB source : {src_ab}")
    print(f"[Build] C  source : {c_root}")
    print(f"[Build] pooled to : {dst}\n")

    rows = []
    for cls in CANDIDATES:
        out_dir = os.path.join(dst, cls)
        os.makedirs(out_dir, exist_ok=True)
        n_ab, aug_ab, ex_ab = copy_class(ab_dirs[cls], out_dir, "AB")
        n_c, aug_c, ex_c = copy_class(c_dirs[cls], out_dir, "C")
        rows.append((cls, n_ab + ex_ab, n_c + ex_c, aug_ab + aug_c))

    print(f"{'Class':<24}{'AB':>8}{'C':>8}{'total':>8}{'aug skipped':>14}")
    tot_ab = tot_c = tot_aug = 0
    for cls, ab, c, aug in rows:
        print(f"{cls:<24}{ab:>8}{c:>8}{ab + c:>8}{aug:>14}")
        tot_ab, tot_c, tot_aug = tot_ab + ab, tot_c + c, tot_aug + aug
    print(f"{'TOTAL':<24}{tot_ab:>8}{tot_c:>8}{tot_ab + tot_c:>8}{tot_aug:>14}")

    print("\nSanity check: AB should be ~8861 images; the Kaggle dataset ~4217 "
          "(about 1000 per class). If C is far from that, check --src_c.")
    print("Next: $env:RETINA_DATASET = \"three\"  then  python split_dataset.py")


if __name__ == "__main__":
    main()