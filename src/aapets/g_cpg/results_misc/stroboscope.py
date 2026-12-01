#!/usr/bin/env python3
"""Combine frames of a moving object on a (roughly) static background into one stroboscopic image.

Pipeline:
  1. align every frame to a reference frame (ORB features + RANSAC homography)
  2. background = per-pixel median of the aligned frames (or --background image)
  3. per frame: colour difference to background -> clean mask -> keep the main object
     (optionally refined with GrabCut)
  4. paste the masked object onto the background, older copies fainter

Usage:
    python stroboscope.py frame_*.png -o composite.png
    python stroboscope.py frame_*.png --threshold 15 --grabcut --save-mask-dir masks
"""
import argparse
import os
import sys

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", help="input frames, in temporal order (shell globs work)")
    p.add_argument("-o", "--output", default="composite.png", help="output file (default: composite.png)")
    p.add_argument("-b", "--background", help="optional robot-free image (same view as --ref frame) used instead of the median")
    p.add_argument("--save-background", help="write the estimated background to this file (to check for ghosting)")
    p.add_argument("--step", type=int, default=1, help="use every Nth input image (default: 1)")

    g = p.add_argument_group("alignment")
    g.add_argument("--no-align", action="store_true", help="skip alignment (camera is perfectly static)")
    g.add_argument("--ref", type=int, default=0, help="index (after --step) of the reference frame (default: 0)")
    g.add_argument("--features", type=int, default=5000, help="max ORB features per frame (default: 5000)")
    g.add_argument("--ransac-px", type=float, default=3.0, help="RANSAC reprojection threshold in px (default: 3)")

    g = p.add_argument_group("mask")
    g.add_argument("--threshold", type=float, default=20.0, help="LAB colour-difference threshold (default: 20)")
    g.add_argument("--open", type=int, default=5, help="opening kernel size, removes thin edge noise (default: 5)")
    g.add_argument("--close", type=int, default=15, help="closing kernel size, fills holes (default: 15)")
    g.add_argument("--min-area", type=int, default=300, help="drop blobs smaller than this many pixels (default: 300)")
    g.add_argument("--group-gap", type=int, default=40,
                   help="blobs closer than this (px) count as one object; only the largest object is kept. "
                        "0 keeps every blob (default: 40)")
    g.add_argument("--grabcut", action="store_true", help="refine each mask with GrabCut")
    g.add_argument("--gc-margin", type=int, default=20, help="GrabCut uncertainty band around the mask in px (default: 20)")
    g.add_argument("--gc-iters", type=int, default=5, help="GrabCut iterations (default: 5)")

    g = p.add_argument_group("output")
    g.add_argument("--min-alpha", type=float, default=0.35, help="opacity of the oldest copy (default: 0.35)")
    g.add_argument("--no-fade", action="store_true", help="paste all copies fully opaque")
    g.add_argument("--save-mask-dir", help="write each frame's final mask to this directory (for tuning)")
    return p.parse_args()


def load(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    return img


def odd(n):
    n = max(int(n), 1)
    return n if n % 2 == 1 else n + 1


def lab_blur(img):
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.int16)


# --------------------------------------------------------------------------- alignment
def align_frames(frames, paths, ref_idx, n_features, ransac_px):
    """Warp every frame into the reference frame's pixel grid. Returns (aligned, valid_masks)."""
    h, w = frames[ref_idx].shape[:2]
    orb = cv2.ORB_create(n_features)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    ref_gray = cv2.cvtColor(frames[ref_idx], cv2.COLOR_BGR2GRAY)
    ref_kp, ref_des = orb.detectAndCompute(ref_gray, None)
    if ref_des is None or len(ref_kp) < 10:
        sys.exit("Not enough features in the reference frame; try --no-align")

    aligned, valid = [], []
    for i, (f, path) in enumerate(zip(frames, paths)):
        if i == ref_idx:
            aligned.append(f)
            valid.append(np.full((h, w), 255, np.uint8))
            continue
        kp, des = orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < 10:
            sys.exit(f"Not enough features in {path}; try --no-align")
        matches = sorted(matcher.match(des, ref_des), key=lambda m: m.distance)[:1000]
        if len(matches) < 10:
            sys.exit(f"Too few feature matches for {path}; try --no-align")
        src = np.float32([kp[m.queryIdx].pt for m in matches])
        dst = np.float32([ref_kp[m.trainIdx].pt for m in matches])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        if H is None:
            sys.exit(f"Could not estimate a homography for {path}; try --no-align")
        print(f"  aligned {os.path.basename(path)}: {int(inl.sum())}/{len(matches)} inlier matches")
        aligned.append(cv2.warpPerspective(f, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        v = cv2.warpPerspective(np.full(f.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        valid.append(cv2.erode(v, np.ones((5, 5), np.uint8)))
    return aligned, valid


# --------------------------------------------------------------------------- masks
def keep_largest_group(mask, gap):
    """Keep only the largest cluster of blobs, where blobs closer than `gap` px form one cluster."""
    if gap <= 0 or not mask.any():
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(gap), odd(gap)))
    n, lbl = cv2.connectedComponents(cv2.dilate(mask, k))
    if n <= 2:
        return mask
    areas = np.bincount(lbl[mask > 0], minlength=n)
    areas[0] = 0
    return mask * (lbl == int(np.argmax(areas))).astype(np.uint8)


def refine_grabcut(img, mask, margin, iters):
    """Refine a rough binary mask with GrabCut (mask initialisation, only on a crop around the object)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    h, w = mask.shape
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, w)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, h)
    roi, m = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]

    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(2 * margin), odd(2 * margin)))
    sure = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(m, band) > 0] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(m, sure) > 0] = cv2.GC_FGD

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask  # e.g. no sure foreground left; keep the rough mask
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    return out


def make_mask(frame, valid, bg_lab, args):
    diff = np.linalg.norm(lab_blur(frame) - bg_lab, axis=2)
    mask = ((diff > args.threshold) & (valid > 0)).astype(np.uint8)
    if args.open > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((args.open, args.open), np.uint8))
    if args.close > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((args.close, args.close), np.uint8))

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    good = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= args.min_area]
    mask = np.isin(lbl, good).astype(np.uint8)

    mask = keep_largest_group(mask, args.group_gap)
    if args.grabcut:
        mask = refine_grabcut(frame, mask, args.gc_margin, args.gc_iters)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask > 0


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    paths = args.images[:: max(args.step, 1)]
    if len(paths) < 2 and not args.background:
        sys.exit("Need at least 2 images (or one image plus --background).")
    if not 0 <= args.ref < len(paths):
        sys.exit(f"--ref {args.ref} is out of range (0..{len(paths) - 1})")

    frames = [load(p) for p in paths]
    shape = frames[0].shape
    for p, f in zip(paths, frames):
        if f.shape != shape:
            sys.exit(f"Size mismatch: {p} is {f.shape}, expected {shape}")

    if args.no_align:
        valid = [np.full(shape[:2], 255, np.uint8) for _ in frames]
    else:
        print("Aligning frames...")
        frames, valid = align_frames(frames, paths, args.ref, args.features, args.ransac_px)

    if args.background:
        bg = load(args.background)
        if bg.shape != shape:
            sys.exit("Background image size differs from the frames.")
    else:
        bg = np.median(frames, axis=0).astype(np.uint8)
    if args.save_background:
        cv2.imwrite(args.save_background, bg)

    bg_lab = lab_blur(bg)
    out = bg.copy()
    if args.save_mask_dir:
        os.makedirs(args.save_mask_dir, exist_ok=True)

    n_frames = len(frames)
    for i, (path, f, v) in enumerate(zip(paths, frames, valid)):
        keep = make_mask(f, v, bg_lab, args)

        if args.save_mask_dir:
            name = os.path.splitext(os.path.basename(path))[0]
            cv2.imwrite(os.path.join(args.save_mask_dir, f"{name}_mask.png"), keep.astype(np.uint8) * 255)

        if args.no_fade or n_frames == 1:
            alpha = 1.0
        else:
            alpha = args.min_alpha + (1.0 - args.min_alpha) * i / (n_frames - 1)
        out[keep] = (alpha * f[keep] + (1 - alpha) * out[keep]).astype(np.uint8)

    cv2.imwrite(args.output, out)
    print(f"Wrote {args.output} ({n_frames} frames)")


if __name__ == "__main__":
    main()