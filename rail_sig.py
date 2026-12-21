"""
Railway Signal Image Analysis System
------------------------------------
Detects the signal board (ROI) automatically, classifies the aspect as
RED / YELLOW / DOUBLE YELLOW / GREEN / UNKNOWN, and produces an Excel
report + charts for the whole dataset.

Dataset layout (folder name = true category, used to mark Correct/Incorrect):

    Dataset/
        Red/            *.jpg
        Yellow/         *.jpg
        Double Yellow/  *.jpg
        Green/          *.jpg
        Unknown/        *.jpg   (optional)

Usage:
    python railway_signal_analysis.py                  # ask for image name
    python railway_signal_analysis.py --image signal_01  # one image, window
    python railway_signal_analysis.py --all            # whole dataset -> report
    python railway_signal_analysis.py --all --show     # also pop up windows
    python railway_signal_analysis.py --dataset D:/imgs --output D:/out

Install:
    pip install opencv-python numpy pandas matplotlib openpyxl pillow
"""

import argparse
import csv
import os
import math
import re
import sys
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # charts are saved to files (works without a display)
import matplotlib.pyplot as plt

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger("railway_signal")
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"
DEFAULT_DATASET = BASE_DIR / "Dataset"
DEFAULT_OUTPUT = BASE_DIR / "Output"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STD_WIDTH = 800  # every image is resized to this width (aspect kept)

CATEGORIES = ["RED", "YELLOW", "DOUBLE YELLOW", "GREEN"]
LABELS = CATEGORIES + ["UNKNOWN"]

CAT_COLOURS = {
    "RED": "#d62728",
    "YELLOW": "#f2c200",
    "DOUBLE YELLOW": "#ff9f1c",
    "GREEN": "#2ca02c",
    "UNKNOWN": "#7f7f7f",
}

# BGR drawing colours
BGR = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 200, 0)}

# Lamp acceptance parameters.
# A real lit signal lamp is: small, round, very bright, and sits on a DARK
# housing.  Trees / grass / bushes are large, irregular, medium brightness
# and surrounded by more foliage - so the "dark surround" test removes them.
STRICT = dict(s_min=90, v_min=190, core_v=215, ring_max=120,
              contrast_min=90, circ=0.60)
RELAXED = dict(s_min=50, v_min=150, core_v=180, ring_max=150,
               contrast_min=50, circ=0.50)


# =====================================================================
# 2. DATASET HELPERS
# =====================================================================
def folder_to_category(name):
    """Map a folder name such as 'Double Yellow' / 'double_yellow' to a label."""
    key = re.sub(r"[^a-z]", "", name.lower())
    if "double" in key:
        return "DOUBLE YELLOW"
    if "yellow" in key:
        return "YELLOW"
    if "red" in key:
        return "RED"
    if "green" in key:
        return "GREEN"
    if "unk" in key:                 # Unknown / Unkown (typo) / unknown_images
        return "UNKNOWN"
    return None


def list_images(dataset_dir):
    """Return supported image files below the dataset directory."""
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        LOGGER.error("Dataset directory does not exist: %s", root)
        return []
    try:
        files = [p for p in root.rglob("*")
                 if p.is_file() and p.suffix.lower() in EXTENSIONS]
    except OSError:
        LOGGER.exception("Could not scan dataset directory: %s", root)
        return []
    return sorted(files, key=lambda p: (str(p.parent).lower(), p.name.lower()))


def find_images(dataset_dir, name):
    """Search ALL dataset folders for an image called `name`
    (with or without extension, case-insensitive)."""
    name = name.strip().strip('"').lower()
    stem = Path(name).stem if Path(name).suffix.lower() in EXTENSIONS else name
    files = list_images(dataset_dir)
    exact = [p for p in files
             if p.stem.lower() == stem or p.name.lower() == name]
    if exact:
        return exact

    # loose fallback so that signal_1 == signal_01 == signal 01
    def loose(x):
        x = re.sub(r"[\s\-]+", "_", x)
        return re.sub(r"(?<!\d)0+(?=\d)", "", x)

    return [p for p in files if loose(p.stem.lower()) == loose(stem)]


def load_image(path):
    """Read an image safely, including paths containing non-ASCII characters."""
    try:
        image_path = Path(path)
        if not image_path.is_file():
            LOGGER.warning("Image file does not exist: %s", image_path)
            return None
        data = np.fromfile(str(image_path), dtype=np.uint8)
        if data.size == 0:
            LOGGER.warning("Image file is empty: %s", image_path)
            return None
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            LOGGER.warning("OpenCV could not decode image: %s", image_path)
            return None
        return image
    except (OSError, ValueError, cv2.error):
        LOGGER.exception("Failed to read image: %s", path)
        return None


def resize_standard(image):
    """Resize an image to a standard width while preserving its aspect ratio."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Input image has invalid dimensions.")
    scale = STD_WIDTH / float(w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(
        image, (STD_WIDTH, max(1, int(round(h * scale)))),
        interpolation=interp
    )


def save_image(path, image):
    """Save an image and report failures instead of silently ignoring them."""
    try:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            LOGGER.error("Cannot save an empty image: %s", destination)
            return False
        success = cv2.imwrite(str(destination), image)
        if not success:
            LOGGER.error("OpenCV could not save image: %s", destination)
        return bool(success)
    except (OSError, cv2.error):
        LOGGER.exception("Failed to save image: %s", path)
        return False


# =====================================================================
# 3. COLOUR MASKS (HSV)
# =====================================================================
def colour_masks(hsv, s_min, v_min):
    def rng(h1, h2):
        return cv2.inRange(hsv, np.array([h1, s_min, v_min]),
                           np.array([h2, 255, 255]))

    # orange-red LED lamps (hue ~8-13) belong to RED; amber/yellow starts at 14
    red = cv2.bitwise_or(rng(0, 13), rng(165, 179))
    yellow = rng(14, 35)
    green = rng(38, 105)
    return {"red": red, "yellow": yellow, "green": green}


# =====================================================================
# 4. LAMP DETECTION (small + round + bright + dark surround)
# =====================================================================
def extract_lamps(hsv, colour, mask, P, ksize=5):
    h_img, w_img = mask.shape
    v_chan = hsv[:, :, 2]

    # join the halo and the over-exposed (whitish) lamp centre.  A bigger
    # kernel (ksize=15) also joins lamps covered by a mesh / grid or glare.
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (ksize, ksize)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    max_r = 0.15 * max(h_img, w_img)     # close-up lamps can be big
    lamps = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        per = cv2.arcLength(c, True)
        if per == 0:
            continue
        circ = 4 * math.pi * area / (per * per)
        if circ < P["circ"]:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 3 or r > max_r:
            continue
        if area / (math.pi * r * r) < 0.5:          # not filled like a disc
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if not 0.6 <= bw / float(bh) <= 1.7:        # not roughly square
            continue

        # ---- local crop around the lamp -----------------------------
        pad = int(2.1 * r) + 2
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        x1, y1 = min(w_img, int(cx) + pad), min(h_img, int(cy) + pad)
        vc = v_chan[y0:y1, x0:x1]

        blob = np.zeros(vc.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1, offset=(-x0, -y0))
        if cv2.countNonZero(blob) == 0:
            continue
        core = float(np.percentile(vc[blob > 0], 90))

        # median hue of the lamp's own colour pixels (red wraps around 0/180)
        hc = hsv[y0:y1, x0:x1, 0].astype(np.int32)
        own = (blob > 0) & (mask[y0:y1, x0:x1] > 0)
        hv = hc[own] if own.any() else hc[blob > 0]
        if colour == "red":
            hv = np.where(hv > 90, hv - 180, hv)
        hue_med = float(np.median(hv))
        sc = hsv[y0:y1, x0:x1, 1]
        sat_med = float(np.median(sc[own])) if own.any() else 0.0

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = (dist > 1.25 * r) & (dist <= 1.9 * r)
        if ring.sum() < 8:
            continue
        # 55th percentile: the dark housing must cover ~half or more of the ring
        ring_med = float(np.percentile(vc[ring], 55))
        contrast = core - ring_med

        # ---- nature / background rejection --------------------------
        if core < P["core_v"]:
            continue
        if ring_med > P["ring_max"] or contrast < P["contrast_min"]:
            continue

        lamps.append(dict(colour=colour, cx=cx, cy=cy, r=r, area=area,
                          contrast=contrast, ring_med=ring_med, hue_med=hue_med, sat_med=sat_med, core=core,
                          contour=c))
    return lamps


def _is_duplicate(l, kept):
    """Same lamp seen twice, or a small piece (mesh cell, glare) inside a
    bigger lamp that is already kept."""
    for u in kept:
        d = math.hypot(u["cx"] - l["cx"], u["cy"] - l["cy"])
        if u["colour"] == l["colour"] and d < 0.6 * (u["r"] + l["r"]):
            return True
        if d < u["r"] and l["r"] < 0.6 * u["r"]:      # lies inside a bigger lamp
            return True
    return False


def find_lamps(hsv, P):
    masks = colour_masks(hsv, P["s_min"], P["v_min"])
    lamps = []
    for colour, mask in masks.items():
        for ksize in (5, 15):                  # small and large lamps
            lamps += extract_lamps(hsv, colour, mask, P, ksize)

    # remove duplicate detections of the same lamp (same colour)
    lamps.sort(key=lambda l: l["area"], reverse=True)
    unique = []
    for l in lamps:
        if not _is_duplicate(l, unique):
            unique.append(l)
    return unique


# =====================================================================
# 5. SIGNAL HEAD (ROI) = best vertical group of similar lamps
# =====================================================================
def best_cluster(lamps):
    best, best_score = [], 0.0
    for seed in lamps:
        r = seed["r"]
        members = [l for l in lamps
                   if abs(l["cx"] - seed["cx"]) <= 1.5 * r
                   and abs(l["cy"] - seed["cy"]) <= 9 * r
                   and 0.5 <= l["r"] / r <= 2.0]
        score = sum(l["contrast"] * l["r"] * l.get("w", 1.0) *
                    min(1.0, max(0.4, l.get("sat_med", 255) / 180.0)) *
                    # a LIT lamp glows (core ~255); leaves / flowers do not
                    min(1.0, max(0.35, (l.get("core", 255) - 185) / 60.0))
                    for l in members)
        if score > best_score:
            best, best_score = members, score
    return best


def rank_clusters(lamps, top=4):
    """All distinct lamp groups, best score first."""
    seen, ranked = set(), []
    for seed in lamps:
        r = seed["r"]
        members = [l for l in lamps
                   if abs(l["cx"] - seed["cx"]) <= 1.5 * r
                   and abs(l["cy"] - seed["cy"]) <= 9 * r
                   and 0.5 <= l["r"] / r <= 2.0]
        key = frozenset(id(l) for l in members)
        if key in seen:
            continue
        seen.add(key)
        score = sum(l["contrast"] * l["r"] * l.get("w", 1.0) for l in members)
        ranked.append((score, members))
    ranked.sort(key=lambda t: t[0], reverse=True)
    return ranked[:top]


def roi_from_lamps(members, shape):
    h, w = shape[:2]
    rmax = max(l["r"] for l in members)
    x1 = min(l["cx"] - l["r"] for l in members) - 2.0 * rmax
    x2 = max(l["cx"] + l["r"] for l in members) + 2.0 * rmax
    y1 = min(l["cy"] - l["r"] for l in members) - 3.5 * rmax
    y2 = max(l["cy"] + l["r"] for l in members) + 3.5 * rmax
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    return x1, y1, x2 - x1, y2 - y1


# Signal board geometry (in lamp radii).  Indian colour-light signals stack the
# lamps  GREEN (top) - YELLOW - RED (bottom)  inside one black board, so the
# colour of the lit lamp tells how much board lies above / below it.
DARK_V = 80                                  # "dark pixel" limit in HSV
BOARD_ABOVE = {"red": 14.0, "yellow": 9.0, "green": 3.0}   # used by fallback
BOARD_BELOW = {"red": 1.6, "yellow": 8.0, "green": 12.0}


def _odd(n):
    n = int(round(n))
    return n + 1 if n % 2 == 0 else n


def fallback_roi(members, shape):
    """Lamp ROI expanded using the signal geometry (used if no dark board)."""
    h_img, w_img = shape[:2]
    top = min(members, key=lambda l: l["cy"])
    bot = max(members, key=lambda l: l["cy"])
    rmax = max(l["r"] for l in members)
    cx = float(np.mean([l["cx"] for l in members]))
    x1 = min(cx - 3.0 * rmax, min(l["cx"] - l["r"] for l in members) - rmax)
    x2 = max(cx + 3.0 * rmax, max(l["cx"] + l["r"] for l in members) + rmax)
    y1 = top["cy"] - top["r"] - BOARD_ABOVE[top["colour"]] * top["r"]
    y2 = bot["cy"] + bot["r"] + BOARD_BELOW[bot["colour"]] * bot["r"]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
    return x1, y1, x2 - x1, y2 - y1


def refine_roi(members, hsv):
    """Detect the FULL signal board (black box, hood to bottom lamp).

    1. dark pixels (V <= ~80) around the lit lamps = signal board
    2. morphology removes thin branches / wires, keeps the thick board
    3. the dark region that holds the lamps -> bounding box (top hood ... )
    4. thin pole is cut off, and the bottom is limited using the lamp colour
    If anything looks wrong the geometric fallback box is used instead.
    """
    h_img, w_img = hsv.shape[:2]
    v_chan = hsv[:, :, 2]
    fallback = fallback_roi(members, hsv.shape)

    rmax = max(l["r"] for l in members)
    rmean = float(np.mean([l["r"] for l in members]))
    top_l = min(members, key=lambda l: l["cy"])
    bot_l = max(members, key=lambda l: l["cy"])
    lx1 = min(l["cx"] - l["r"] for l in members)
    lx2 = max(l["cx"] + l["r"] for l in members)
    ly1 = top_l["cy"] - top_l["r"]
    ly2 = bot_l["cy"] + bot_l["r"]

    # search window around the lamps
    wx1, wx2 = max(0, int(lx1 - 10 * rmax)), min(w_img, int(lx2 + 10 * rmax))
    wy1, wy2 = max(0, int(ly1 - 24 * rmax)), min(h_img, int(ly2 + 12 * rmax))
    crop = v_chan[wy1:wy2, wx1:wx2]
    if crop.size == 0:
        return fallback, False

    thr = float(np.clip(np.mean([l["ring_med"] for l in members]) + 25,
                        DARK_V, 130))
    dark = ((crop <= thr) * 255).astype(np.uint8)
    for l in members:                                  # lamps belong to board
        cv2.drawContours(dark, [l["contour"]], -1, 255, -1,
                         offset=(-wx1, -wy1))

    def ell(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, ell(_odd(max(3, 0.5 * rmean))))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, ell(_odd(max(3, 0.9 * rmean))))
    for l in members:                                  # opening must keep lamps
        cv2.drawContours(dark, [l["contour"]], -1, 255, -1,
                         offset=(-wx1, -wy1))

    _, labels = cv2.connectedComponents(dark, connectivity=8)
    ids = set()
    for l in members:
        yy = int(np.clip(l["cy"] - wy1, 0, labels.shape[0] - 1))
        xx = int(np.clip(l["cx"] - wx1, 0, labels.shape[1] - 1))
        if labels[yy, xx] > 0:
            ids.add(int(labels[yy, xx]))
    if not ids:
        return fallback, False
    comp = np.isin(labels, list(ids))
    # only the columns around the lamps can belong to this head
    # (dark trunks, arms or a junction box beside it are not part of it)
    cx_mid = float(np.mean([l["cx"] for l in members])) - wx1
    xs = np.arange(comp.shape[1])
    comp[:, np.abs(xs - cx_mid) > (4.5 * rmax + (lx2 - lx1) / 2.0)] = False

    # rows: stop where the board narrows to a pole
    widths = comp.sum(axis=1)
    lo = int(np.clip(ly1 - wy1, 0, len(widths) - 1))
    hi = int(np.clip(ly2 - wy1, 0, len(widths) - 1))
    ref_w = max(1.5 * rmean, float(np.median(widths[lo:hi + 1])))
    ok = widths >= 0.55 * ref_w
    gap = max(2, int(rmean * 0.4))
    ok = np.convolve(ok.astype(int), np.ones(2 * gap + 1), "same") > 0
    top, bot = lo, hi
    while top > 0 and ok[top - 1]:
        top -= 1
    while bot < len(ok) - 1 and ok[bot + 1]:
        bot += 1
    # bottom light + the housing under it (more if lamps are expected below)
    cap = int(ly2 - wy1 + BOARD_BELOW[bot_l["colour"]] * bot_l["r"])
    bot = min(bot, cap)

    sub = comp[top:bot + 1]
    cols = np.where(sub.sum(axis=0) >= 0.2 * sub.shape[0])[0]
    if cols.size == 0:
        return fallback, False

    x1, x2 = wx1 + int(cols.min()), wx1 + int(cols.max())
    y1, y2 = wy1 + top, wy1 + bot
    m = 0.8 * rmax                                     # every lamp inside
    x1, y1 = min(x1, int(lx1 - m)), min(y1, int(ly1 - m))
    x2, y2 = max(x2, int(lx2 + m)), max(y2, int(ly2 + m))
    x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
    x2, y2 = min(w_img, x2 + 4), min(h_img, y2 + 4)
    w, h = x2 - x1, y2 - y1

    # sanity: a board is not enormous (dark trees merged) and not tiny
    if w > 14 * rmax or h > 34 * rmax or w < 2 * rmax or h < 2.5 * rmax:
        return fallback, False
    # a real signal head is a SOLID dark box; branches / shadows are sparse
    solid = comp[top:bot + 1, int(cols.min()):int(cols.max()) + 1]
    if solid.size == 0 or float(solid.mean()) < 0.5:
        return fallback, False
    return (x1, y1, w, h), True


def pixel_counts(hsv, roi):
    """Red / Yellow / Green pixels (colour ranges) inside the signal box."""
    x, y, w, h = roi
    masks = colour_masks(hsv[y:y + h, x:x + w], STRICT["s_min"],
                         STRICT["v_min"])
    return {k: int(cv2.countNonZero(v)) for k, v in masks.items()}


# =====================================================================
# 6. CLASSIFICATION
# =====================================================================
def classify(members, shape, hsv=None):
    """Return a dict with category, pixel counts, confidence, roi, ..."""
    result = dict(category="UNKNOWN", red=0, yellow=0, green=0,
                  yellow_lamps=0, confidence=0, roi=None, lamps=[],
                  route="NO ROUTE", route_lamps=0, route_points=[],
                  lamp_mask=np.zeros(shape[:2] + (3,), np.uint8))
    if not members:
        return result

    counts = {"red": 0, "yellow": 0, "green": 0}
    lamp_count = {"red": 0, "yellow": 0, "green": 0}
    for l in members:
        m = np.zeros(shape[:2], np.uint8)
        cv2.drawContours(m, [l["contour"]], -1, 255, -1)
        counts[l["colour"]] += cv2.countNonZero(m)
        lamp_count[l["colour"]] += 1
        result["lamp_mask"][m > 0] = BGR[l["colour"]]

    # A small lamp of another colour next to a clearly bigger lamp is glare /
    # a reflection / a distant light, not a second aspect: ignore it.
    # (Two lamps of similar size and different colour stay "mixed" = UNKNOWN.)
    dom_colour = max(counts, key=counts.get)
    others = sum(v for k, v in counts.items() if k != dom_colour)
    if others and counts[dom_colour] >= 2 * others:
        members = [l for l in members if l["colour"] == dom_colour]
        for c in lamp_count:
            if c != dom_colour:
                lamp_count[c] = 0
                counts[c] = 0

    # classify by COUNTING the lit lights
    n_r, n_y, n_g = (lamp_count["red"], lamp_count["yellow"],
                     lamp_count["green"])
    if n_r >= 1 and n_y == 0 and n_g == 0:
        category, dominant = "RED", "red"
    elif n_g >= 1 and n_r == 0 and n_y == 0:
        category, dominant = "GREEN", "green"
    elif n_y >= 2 and n_r == 0 and n_g == 0:
        category, dominant = "DOUBLE YELLOW", "yellow"
    elif n_y == 1 and n_r == 0 and n_g == 0:
        category, dominant = "YELLOW", "yellow"
    else:                              # mixed / contradicting lights
        category, dominant = "UNKNOWN", None

    if dominant is None:
        confidence = 0
    else:
        total = sum(counts.values())
        dominance = counts[dominant] / float(total) if total else 0
        contrast = np.mean([l["contrast"] for l in members])
        confidence = 100.0 * (0.6 * dominance
                              + 0.4 * min(1.0, contrast / 160.0))

    board_found = False
    if hsv is not None:
        roi, board_found = refine_roi(members, hsv)
        counts = pixel_counts(hsv, roi)      # colour pixels inside the box
    else:
        roi = roi_from_lamps(members, shape)

    result.update(category=category, red=counts["red"],
                  yellow=counts["yellow"], green=counts["green"],
                  yellow_lamps=lamp_count["yellow"],
                  confidence=int(round(confidence)),
                  roi=roi, lamps=members, board_found=board_found)
    return result


def normalize_image(img):
    """Even out exposure / noise so the same thresholds work on dark,
    washed-out or noisy photos.  (Image is already resized to STD_WIDTH.)

    - light denoising (JPEG blocks, grain)
    - lightness stretch: only if the photo does not use the full 0-255 range
      (colours / hue are left untouched, so lamp colours stay reliable)
    """
    out = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 5, 15)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    lo, hi = np.percentile(light, (1, 99.5))
    if hi - lo >= 30 and (lo > 12 or hi < 245):
        stretched = (light.astype(np.float32) - lo) * 255.0 / (hi - lo)
        lab[:, :, 0] = np.clip(stretched, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out


def _core_hue(hsv, lamp):
    """Median hue of the saturated pixels in the middle of a lamp.
    (red is returned as a small/negative number: -12 ... 13)"""
    h_img, w_img = hsv.shape[:2]
    cx, cy, r = int(lamp["cx"]), int(lamp["cy"]), 0.5 * lamp["r"]
    x0, x1 = max(0, int(cx - r)), min(w_img, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h_img, int(cy + r) + 1)
    sub = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    sub = sub[(sub[:, 1] >= 80) & (sub[:, 2] >= 150)]
    if len(sub) < 5:
        return None
    hue = np.where(sub[:, 0] > 150, sub[:, 0] - 180, sub[:, 0])
    return float(np.median(hue))


def merge_concentric(lamps, hsv):
    """One physical lamp can look like two: a red LED lamp has a red rim and an
    orange/yellow centre.  Lamps of different colour on the same spot are
    merged into one lamp:
      - red + yellow : RED if the rim is true red (hue <= 8) or the lamp's
                       core is red/orange-red (hue <= 13); otherwise YELLOW
      - other pairs  : the bigger (outer) lamp wins
    """
    kept = []
    for l in sorted(lamps, key=lambda x: x["area"], reverse=True):
        clash = None
        for u in kept:
            if (u["colour"] != l["colour"] and
                    math.hypot(u["cx"] - l["cx"], u["cy"] - l["cy"])
                    < 0.5 * max(u["r"], l["r"])):
                clash = u
                break
        if clash is None:
            kept.append(l)
            continue
        pair = (clash, l)
        red = next((x for x in pair if x["colour"] == "red"), None)
        yel = next((x for x in pair if x["colour"] == "yellow"), None)
        if red is not None and yel is not None:
            outer = clash if clash["r"] >= l["r"] else l
            core = _core_hue(hsv, outer)
            is_red = red["hue_med"] <= 8 or (core is not None and core <= 13)
            winner = red if is_red else yel
        else:
            winner = clash if clash["r"] >= l["r"] else l
        if winner is l:
            kept.remove(clash)
            kept.append(l)
    return kept


def _ring_median(v_chan, cx, cy, r, a=1.3, b=2.2, pct=55):
    h_img, w_img = v_chan.shape
    pad = int(b * r) + 2
    x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
    x1, y1 = min(w_img, int(cx) + pad), min(h_img, int(cy) + pad)
    vc = v_chan[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist > a * r) & (dist <= b * r)
    if ring.sum() < 8:
        return 255.0
    return float(np.percentile(vc[ring], pct))


def detect_route(hsv, members, roi):
    """Route indicator = 3-5 small WHITE lamps in a diagonal line ABOVE the
    main signal.  Diagonal going up-left = LEFT, up-right = RIGHT, anything
    else (vertical, horizontal, nothing found) = NO ROUTE."""
    out = dict(route="NO ROUTE", route_lamps=0, route_points=[])
    if not members or roi is None:
        return out
    h_img, w_img = hsv.shape[:2]
    v_chan = hsv[:, :, 2]
    rmain = float(np.median([l["r"] for l in members]))
    top_edge = min(l["cy"] for l in members) - rmain      # above the lit lamp
    rx, ry, rw, rh = roi
    x1, x2 = max(0, int(rx - 2.0 * rw)), min(w_img, int(rx + 3.0 * rw))
    y1, y2 = max(0, int(ry - 1.0 * rh)), min(h_img, int(top_edge))
    if y2 - y1 < 10 or x2 - x1 < 10:
        return out

    sub = hsv[y1:y2, x1:x2]
    white = (((sub[:, :, 1] <= 70) & (sub[:, :, 2] >= 215)) * 255).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if area < 6 or per == 0:
            continue
        if 4 * math.pi * area / (per * per) < 0.5:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        cx, cy = cx + x1, cy + y1
        if r < 2 or r > max(1.2 * rmain, 6):             # "small" lamps
            continue
        if any(math.hypot(cx - l["cx"], cy - l["cy"]) < 1.5 * (r + l["r"])
               for l in members):
            continue
        if _ring_median(v_chan, cx, cy, r) > 130:        # needs dark housing
            continue
        cands.append((cx, cy, r))
    if len(cands) < 3:
        return out

    cands = sorted(cands, key=lambda t: -t[2])[:14]
    best = []
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            (ax, ay, ar), (bx, by, br) = cands[i], cands[j]
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            if length < 2 * (ar + br) * 0.8:
                continue
            tol = max(3.0, 0.7 * (ar + br) / 2)
            group = []
            for (px, py, pr) in cands:
                dist = abs(dy * (px - ax) - dx * (py - ay)) / length
                if dist <= tol and 0.5 <= pr / ar <= 2.0:
                    group.append((px, py, pr))
            if len(group) > len(best):
                best = group
    if not 3 <= len(best) <= 5:
        return out

    pts = sorted(best, key=lambda t: t[1])               # top lamp first
    top, bottom = pts[0], pts[-1]
    dx = top[0] - bottom[0]
    rise = bottom[1] - top[1]
    angle = math.degrees(math.atan2(rise, abs(dx)))     # from horizontal
    out["route_lamps"] = len(pts)
    out["route_points"] = [(int(p[0]), int(p[1]), int(p[2])) for p in pts]
    if 20 <= angle <= 80:
        out["route"] = "LEFT" if dx < 0 else "RIGHT"
    return out


def analyse_image(image):
    """Resize -> HSV -> lamp detection -> ROI -> classification."""
    img = resize_standard(image)              # standard resolution
    norm = normalize_image(img)               # normalised copy for analysis
    hsv = cv2.cvtColor(cv2.GaussianBlur(norm, (3, 3), 0), cv2.COLOR_BGR2HSV)

    # strict lamps count fully, relaxed ones (dim / mesh-covered) a bit less;
    # the biggest, most contrasty lamp group = the main signal in the photo
    lamps = []
    for P, weight in ((STRICT, 1.0), (RELAXED, 0.7)):
        for l in find_lamps(hsv, P):
            l["w"] = weight
            lamps.append(l)
    lamps.sort(key=lambda l: l["area"], reverse=True)   # big lamps first
    unique = []
    for l in lamps:
        if not _is_duplicate(l, unique):
            unique.append(l)
    unique = merge_concentric(unique, hsv)
    # A real signal lamp sits inside a dark signal head.  Spots on the ballast,
    # sunlit leaves, train head-lights etc. have no head around them, so a
    # group whose dark board is NOT found is heavily down-weighted.
    members, best_adj = [], 0.0
    ranking = []
    for score, group in rank_clusters(unique):
        _, found = refine_roi(group, hsv)
        adj = score * (1.0 if found else 0.3)
        ranking.append((adj, found, group))
        if adj > best_adj:
            members, best_adj = group, adj

    res = classify(members, img.shape, hsv)
    res.update(detect_route(hsv, members, res["roi"]))
    res["image"] = img
    res["hsv"] = hsv
    res["candidates"] = unique
    res["ranking"] = ranking
    return finalize(res)


# =====================================================================
# 6b. HUMAN-IN-THE-LOOP (HITL)
#     The machine decides; when it is unsure, a human confirms or corrects.
#     Every human decision is stored in Output/human_feedback.csv and is
#     re-applied automatically the next time the same image is processed.
# =====================================================================
REVIEW_CONF = 70                       # below this confidence -> ask a human
LABEL_KEYS = {"1": "RED", "2": "YELLOW", "3": "DOUBLE YELLOW",
              "4": "GREEN", "5": "UNKNOWN"}
FEEDBACK_COLS = ["timestamp", "image_path", "image_name", "machine_category",
                 "human_category", "action", "points", "reasons"]


def review_flags(res):
    """Reasons why this result should be checked by a human (empty = fine)."""
    reasons = []
    if res["category"] == "UNKNOWN":
        reasons.append("no clear signal or contradicting lights")
    elif res["confidence"] < REVIEW_CONF:
        reasons.append("low confidence (%d%%)" % res["confidence"])
    if res["lamps"] and not res.get("board_found", True):
        reasons.append("signal board not found")
    ranked = sorted(res.get("ranking") or [], key=lambda t: -t[0])
    if len(ranked) >= 2 and ranked[0][0] > 0:
        c0 = {l["colour"] for l in ranked[0][2]}
        c1 = {l["colour"] for l in ranked[1][2]}
        if c1 != c0 and ranked[1][0] >= 0.35 * ranked[0][0]:
            reasons.append("another lamp group (%s) scored close"
                           % "/".join(sorted(c1)))
    return reasons


def finalize(res):
    res["machine_category"] = res["category"]
    res["review_reasons"] = review_flags(res)
    res["review_status"] = "Needs Review" if res["review_reasons"] else "Auto"
    return res


def lamp_from_click(hsv, pt, radius=40):
    """Build a lamp from a human click on a lit lamp (finds the coloured,
    bright blob under / next to the click)."""
    h_img, w_img = hsv.shape[:2]
    x, y = int(pt[0]), int(pt[1])
    x0, x1 = max(0, x - radius), min(w_img, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h_img, y + radius + 1)
    sub = hsv[y0:y1, x0:x1]
    lit = (((sub[:, :, 1] >= 40) & (sub[:, :, 2] >= 140)) * 255).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(lit, connectivity=8)
    if n <= 1:
        return None
    ly, lx = min(max(y - y0, 0), lit.shape[0] - 1), min(max(x - x0, 0), lit.shape[1] - 1)
    comp = int(labels[ly, lx])
    if comp == 0:                                   # nearest coloured blob
        best, bd = 0, 1e9
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 10:
                continue
            d = math.hypot(cents[i][0] - lx, cents[i][1] - ly)
            if d < bd:
                best, bd = i, d
        comp = best
    if comp == 0:
        return None
    mask = ((labels == comp) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    hv = sub[:, :, 0][labels == comp].astype(np.int32)
    hv = np.where(hv > 150, hv - 180, hv)
    hue = float(np.median(hv))
    colour = "red" if hue <= 13 else ("yellow" if hue <= 36 else "green")
    c = c + np.array([[[x0, y0]]], dtype=c.dtype)   # back to full-image coords
    cx, cy = cx + x0, cy + y0
    v_chan = hsv[:, :, 2]
    ring = _ring_median(v_chan, cx, cy, max(r, 3.0))
    core = float(np.percentile(sub[:, :, 2][labels == comp], 90))
    return dict(colour=colour, cx=cx, cy=cy, r=max(r, 3.0),
                area=float(cv2.contourArea(c)), contrast=max(60.0, core - ring),
                ring_med=ring, hue_med=hue,
                sat_med=float(np.median(sub[:, :, 1][labels == comp])),
                contour=c, w=1.0)


def analyse_with_points(image, points):
    """Re-analyse an image using lamps that a HUMAN pointed at (std coords)."""
    img = resize_standard(image)
    norm = normalize_image(img)
    hsv = cv2.cvtColor(cv2.GaussianBlur(norm, (3, 3), 0), cv2.COLOR_BGR2HSV)
    members = []
    for p in points:
        lamp = lamp_from_click(hsv, p)
        if lamp is not None and not _is_duplicate(lamp, members):
            members.append(lamp)
    res = classify(members, img.shape, hsv)
    res.update(detect_route(hsv, members, res["roi"]))
    res.update(image=img, hsv=hsv, candidates=members, ranking=[],
               human_points=[tuple(map(int, p)) for p in points])
    return finalize(res)


# ---- stored human decisions ------------------------------------------
def _feedback_file(out_dir):
    return Path(out_dir) / "human_feedback.csv"


def load_feedback(out_dir):
    """{image path: last human decision}"""
    p = _feedback_file(out_dir)
    if not p.exists():
        return {}
    try:
        with open(p, newline="", encoding="utf-8") as fh:
            return {row["image_path"]: row for row in csv.DictReader(fh)}
    except Exception:
        return {}


def save_feedback(out_dir, path, res, human, action):
    p = _feedback_file(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    pts = ";".join("%d,%d" % (a, b) for a, b in res.get("human_points", []))
    with open(p, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEEDBACK_COLS)
        if new:
            w.writeheader()
        w.writerow(dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                        image_path=str(Path(path).resolve()),
                        image_name=Path(path).name,
                        machine_category=res["machine_category"],
                        human_category=human, action=action, points=pts,
                        reasons=" | ".join(res.get("review_reasons", []))))


def override_label(res, category):
    """Human sets the label directly.  The old box no longer applies."""
    res = dict(res)                              # work on a copy
    if category != res["category"]:
        res["category"] = category
        res["roi"], res["lamps"] = None, []
        res["lamp_mask"] = np.zeros_like(res["lamp_mask"])
        res["board_found"] = False
    return res


def mark_human(res, human, machine, action):
    res = dict(res)                              # work on a copy
    res["machine_category"] = machine
    res["review_reasons"] = []
    res["review_status"] = "Human Corrected" if human != machine \
        else "Human Verified"
    res["confidence"] = 100                     # a human decided
    res["human_action"] = action
    return res


def apply_feedback(image, res, row):
    """Re-apply a stored human decision to a freshly analysed image."""
    machine = res["category"]
    human = row["human_category"].upper()
    pts = [tuple(int(v) for v in p.split(",")) for p in row["points"].split(";")
           if p] if row.get("points") else []
    if pts:
        try:
            res = analyse_with_points(image, pts)
        except (ValueError, cv2.error, IndexError, KeyError):
            LOGGER.exception("Could not re-apply saved click feedback.")
    if human not in LABEL_KEYS.values():
        LOGGER.warning("Ignoring invalid saved human label: %s", human)
        return res
    if res["category"] != human:
        res = override_label(res, human)
    return mark_human(res, human, machine, row.get("action", "stored"))


def analyse_with_feedback(image, path, fb):
    res = analyse_image(image)
    row = fb.get(str(Path(path).resolve()))
    return apply_feedback(image, res, row) if row else res


def pick_points(img, title, max_w=1400):
    """Show the image; the human clicks each LIT lamp, then presses a key."""
    h, w = img.shape[:2]
    scale = min(1.0, max_w / float(w))
    disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 \
        else img.copy()
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(disp, "Click each LIT lamp, then press Enter  (Esc = cancel)",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((int(x / scale), int(y / scale)))
            cv2.circle(disp, (x, y), 9, (255, 0, 255), 2)
            cv2.imshow(title, disp)

    if not GUI:
        print("   (GUI is off - cannot click.)")
        return []
    try:
        cv2.namedWindow(title)
        cv2.setMouseCallback(title, on_mouse)
        cv2.imshow(title, disp)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
    except cv2.error:
        print("   (No GUI available for clicking.)")
        return []
    return [] if key in (27, ord("q")) else pts


# =====================================================================
# 7. VISUALISATION
# =====================================================================
def annotate(res):
    out = res["image"].copy()
    label = res["category"] + " SIGNAL" if res["category"] != "UNKNOWN" \
        else "UNKNOWN"

    for l in res["lamps"]:
        cv2.circle(out, (int(l["cx"]), int(l["cy"])), int(l["r"]) + 3,
                   BGR[l["colour"]], 2)

    if res["roi"] is not None:
        x, y, w, h = res["roi"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 3)  # GREEN box
        ty = y - 10 if y > 35 else y + h + 28
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(out, (x, ty - th - 6), (x + tw + 8, ty + 6),
                      (0, 0, 0), -1)
        cv2.putText(out, label, (x + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)
    else:
        cv2.putText(out, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 165, 255), 3)

    # route indicator: white lamps, the line through them, and the result
    pts = res.get("route_points") or []
    for (px, py, pr) in pts:
        cv2.circle(out, (px, py), pr + 4, (255, 200, 0), 2)
    if len(pts) >= 2:
        cv2.line(out, pts[0][:2], pts[-1][:2], (255, 200, 0), 2)
    text = "ROUTE: %s (%d lamps)" % (res.get("route", "NO ROUTE"),
                                     res.get("route_lamps", 0))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = out.shape[0] - 12
    cv2.rectangle(out, (8, ty - th - 8), (16 + tw, ty + 6), (0, 0, 0), -1)
    cv2.putText(out, text, (12, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 200, 0), 2)
    return out


def make_panel(res):
    """Original | HSV view | detected lamps | result with green box."""
    def tag(img, text):
        img = img.copy()
        cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        return img

    hsv_view = cv2.cvtColor(res["hsv"], cv2.COLOR_HSV2BGR)
    panels = [tag(res["image"], "Original"),
              tag(hsv_view, "Normalised + HSV"),
              tag(res["lamp_mask"], "Detected lamps"),
              tag(annotate(res), "Result")]
    return np.hstack(panels)


def show_window(title, img, max_w=1600):
    if not GUI:
        return -1
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)))
    cv2.imshow(title, img)
    return cv2.waitKey(0) & 0xFF


# =====================================================================
# 8. REPORT, STATISTICS, CHARTS
# =====================================================================
def verdict(actual, detected):
    """Correct if same, Incorrect if different, Unknown if detected UNKNOWN."""
    if actual is None:
        return "Unknown" if detected == "UNKNOWN" else "Not evaluated"
    if detected == actual:
        return "Correct"
    if detected == "UNKNOWN":
        return "Unknown"
    return "Incorrect"


def build_report_df(records):
    """Excel 'Report' sheet - same values as the printed output."""
    rows = []
    for r in records:
        rows.append({
            "Image Name": r["name"],
            "Signal File Path": r["path"],
            "Actual Category": r["actual"].title() if r["actual"] else "N/A",
            "Detected Colour": r["colour"],
            "Detected Category": r["category"],
            "Red Pixel Count": r["red"],
            "Yellow Pixel Count": r["yellow"],
            "Green Pixel Count": r["green"],
            "Yellow Lamps Found": r["yellow_lamps"],
            "Route": r["route"],
            "Route Lamps": r["route_lamps"],
            "Confidence Score (%)": r["confidence"],
            "Machine Category": r["machine"],
            "Review Status": r["review_status"],
            "Review Reason": r["review_reason"],
            "Classification Result": verdict(r["actual"], r["detected"]),
        })
    return pd.DataFrame(rows)


def upper_cats(df):
    """Internal copy with UPPER-case categories (used for statistics)."""
    d = df.copy()
    for col in ("Actual Category", "Detected Category"):
        d[col] = d[col].str.upper()
    return d


def title_cats(table, col):
    """Display copy: 'DOUBLE YELLOW' -> 'Double Yellow', 'TOTAL' -> 'Total'."""
    t = table.copy()
    t[col] = t[col].map(lambda x: str(x).title())
    return t


def build_summary(df):
    counts = df["Detected Category"].value_counts()
    rows = [{"Category": c, "Number of Images": int(counts.get(c, 0))}
            for c in LABELS]
    s = pd.DataFrame(rows)
    total = int(s["Number of Images"].sum())
    s["Percentage (%)"] = (s["Number of Images"] / total * 100).round(1) \
        if total else 0
    s.loc[len(s)] = ["TOTAL", total, 100.0 if total else 0]
    return s


def build_stats(df):
    known = df[df["Actual Category"].isin(LABELS)]
    if known.empty:
        return pd.DataFrame()
    cats = CATEGORIES + (["UNKNOWN"] if (known["Actual Category"]
                                         == "UNKNOWN").any() else [])
    rows = []
    for c in cats:
        sub = known[known["Actual Category"] == c]
        n = len(sub)
        correct = int((sub["Detected Category"] == c).sum())
        unknown = 0 if c == "UNKNOWN" else \
            int((sub["Detected Category"] == "UNKNOWN").sum())
        wrong = n - correct - unknown
        rows.append({
            "Actual Category": c, "Total Images": n,
            "Correctly Classified": correct,
            "Incorrectly Classified": wrong,
            "Unidentified (Unknown)": unknown,
            "Accuracy (%)": round(correct / n * 100, 1) if n else 0,
            "Avg Confidence (%)": round(sub["Confidence Score (%)"].mean(), 1)
            if n else 0,
        })
    t = pd.DataFrame(rows)
    tot = t[["Total Images", "Correctly Classified", "Incorrectly Classified",
             "Unidentified (Unknown)"]].sum()
    t.loc[len(t)] = ["OVERALL", tot.iloc[0], tot.iloc[1], tot.iloc[2],
                     tot.iloc[3],
                     round(tot.iloc[1] / tot.iloc[0] * 100, 1)
                     if tot.iloc[0] else 0,
                     round(known["Confidence Score (%)"].mean(), 1)]
    return t


def make_charts(df, summary, stats, out_dir):
    paths = []
    data = summary[summary["Category"] != "TOTAL"]

    # ---- bar chart --------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(data["Category"], data["Number of Images"],
                  color=[CAT_COLOURS[c] for c in data["Category"]])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                int(b.get_height()), ha="center", va="bottom")
    ax.set_title("Detected Signal Categories")
    ax.set_ylabel("Number of images")
    fig.tight_layout()
    p = out_dir / "chart_bar_detected.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    # ---- pie chart --------------------------------------------------
    nz = data[data["Number of Images"] > 0]
    if not nz.empty:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(nz["Number of Images"], labels=nz["Category"],
               colors=[CAT_COLOURS[c] for c in nz["Category"]],
               autopct="%1.1f%%", startangle=90)
        ax.set_title("Percentage Distribution")
        fig.tight_layout()
        p = out_dir / "chart_pie_distribution.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)

    # ---- per-category detection statistics + confusion matrix -------
    if not stats.empty:
        s = stats[stats["Actual Category"] != "OVERALL"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(s))
        ax.bar(x, s["Correctly Classified"], label="Correct", color="#2ca02c")
        ax.bar(x, s["Incorrectly Classified"],
               bottom=s["Correctly Classified"], label="Incorrect",
               color="#d62728")
        ax.bar(x, s["Unidentified (Unknown)"],
               bottom=s["Correctly Classified"] + s["Incorrectly Classified"],
               label="Unknown", color="#7f7f7f")
        for i, acc in enumerate(s["Accuracy (%)"]):
            ax.text(i, s["Total Images"].iloc[i] + 0.1, "%.0f%%" % acc,
                    ha="center", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(s["Actual Category"])
        ax.set_ylabel("Number of images")
        ax.set_title("Detection Statistics per Category")
        ax.legend()
        fig.tight_layout()
        p = out_dir / "chart_bar_accuracy.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)

        known = df[df["Actual Category"].isin(LABELS)]
        rows_ = [c for c in LABELS if c in CATEGORIES
                 or (known["Actual Category"] == c).any()]
        cm = pd.crosstab(known["Actual Category"], known["Detected Category"]
                         ).reindex(index=rows_, columns=LABELS,
                                   fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=30, ha="right")
        ax.set_yticks(range(len(rows_)))
        ax.set_yticklabels(rows_)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm.values[i, j], ha="center", va="center")
        ax.set_xlabel("Detected")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        p = out_dir / "chart_confusion_matrix.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def write_excel(df, summary, stats, chart_paths, path):
    from openpyxl.styles import Font, PatternFill, Alignment

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Report", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        if not stats.empty:
            stats.to_excel(xw, sheet_name="Statistics", index=False)

        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.alignment = Alignment(horizontal="center",
                                           wrap_text=True)
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0
                            for c in col)
                ws.column_dimensions[col[0].column_letter].width = \
                    min(max(12, width + 3), 50)
            ws.freeze_panes = "A2"

        try:  # embed charts (needs Pillow)
            from openpyxl.drawing.image import Image as XLImage
            ws = xw.book.create_sheet("Charts")
            row = 1
            for p in chart_paths:
                img = XLImage(str(p))
                img.width, img.height = img.width * 0.6, img.height * 0.6
                ws.add_image(img, "A%d" % row)
                row += int(img.height / 20) + 3
        except Exception as e:
            print("Charts not embedded in Excel (%s); PNG files are saved." % e)


# =====================================================================
# 9. MAIN
# =====================================================================
DETECTED_COLOUR = {"RED": "Red", "YELLOW": "Yellow",
                   "DOUBLE YELLOW": "Yellow", "GREEN": "Green",
                   "UNKNOWN": "None"}


def result_fields(res):
    """The values printed on screen AND written to Excel (same source)."""
    cat = res["category"]
    return dict(colour=DETECTED_COLOUR[cat], category=cat.title(),
                red=int(res["red"]), yellow=int(res["yellow"]),
                green=int(res["green"]), yellow_lamps=int(res["yellow_lamps"]),
                confidence=int(res["confidence"]), route=res["route"],
                route_lamps=int(res["route_lamps"]),
                review_status=res["review_status"],
                review_reason=" | ".join(res["review_reasons"]),
                machine=res["machine_category"].title())


def print_result(image_name, res):
    """Per-image output (challenge format + route indicator)."""
    fd = result_fields(res)
    cat = res["category"]
    print("\nInput: %s" % image_name)
    print("Output:")
    print("- Image Name: %s" % image_name)
    print("- Detected Colour: %s" % fd["colour"])
    print("- Red Pixel Count: %d" % fd["red"])
    print("- Yellow Pixel Count: %d" % fd["yellow"])
    print("- Green Pixel Count: %d" % fd["green"])
    print("- Classification: %s" % fd["category"])
    print("- Confidence Score: %d%%" % fd["confidence"])
    print("- Route: %s" % fd["route"])
    print("- Route Lamps: %d" % fd["route_lamps"])
    print("- Review Status: %s" % fd["review_status"])
    if fd["review_reason"]:
        print("- Review Reason: %s" % fd["review_reason"])
    label = cat + " SIGNAL" if cat != "UNKNOWN" else "UNKNOWN"
    print("\n>>> %s : %s <<<" % (Path(image_name).stem, label))


DEBUG = False
GUI = True            # False (--no-gui): never open windows


def print_debug(res):
    print("\n[debug] lamps accepted by the filters (colour, radius, contrast):")
    for l in sorted(res["candidates"], key=lambda l: -l["r"])[:15]:
        print("   %-6s at (%4d,%4d) r=%-3d contrast=%-4d weight=%.1f" %
              (l["colour"], l["cx"], l["cy"], l["r"], l["contrast"], l.get("w", 1)))
    print("[debug] lamp groups: score (after head check) / dark head found")
    for adj, found, g in res["ranking"]:
        print("   %8.0f  head=%-5s lamps=%s" %
              (adj, found, [(l["colour"], int(l["r"])) for l in g]))


def _tag(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (210, 38), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def human_review(image, res, path, out_dir):
    """Ask a human to confirm / correct the machine result.  Returns the
    (possibly new) result and stores the decision."""
    if res["review_reasons"]:
        print("\n!! NEEDS HUMAN REVIEW: " + "; ".join(res["review_reasons"]))
    else:
        print("\nHuman review (optional):")
    print("   Enter = accept   |   c = click the lit lamp(s) to correct it")
    print("   1 Red   2 Yellow   3 Double Yellow   4 Green   5 Unknown   |   s = skip")
    try:
        choice = input("   Your decision> ").strip().lower()
    except EOFError:
        choice = "s"
    machine = res["machine_category"]

    if choice in ("s", "skip"):
        return res
    if choice == "":
        new, action = res, "confirmed"
        human = res["category"]
    elif choice in LABEL_KEYS:
        human, action = LABEL_KEYS[choice], "label"
        new = override_label(res, human)
    elif choice == "c":
        pts = pick_points(annotate(res), "Click the lit lamp(s)")
        if not pts:
            print("   No lamp clicked - result unchanged.")
            return res
        new = analyse_with_points(image, pts)
        human, action = new["category"], "clicked"
        print("   Your clicks give: %s" % human.title())
        try:
            ans = input("   Enter = accept, or 1-5 to set the label> ").strip()
        except EOFError:
            ans = ""
        if ans in LABEL_KEYS and LABEL_KEYS[ans] != human:
            human = LABEL_KEYS[ans]
            new = override_label(new, human)
            action = "clicked+label"
    else:
        print("   Not understood - result unchanged.")
        return res

    new = mark_human(new, human, machine, action)
    save_feedback(out_dir, path, new, human, action)
    print("   Saved your decision (%s) to %s" % (new["review_status"],
                                                _feedback_file(out_dir)))
    return new


def check_one(dataset_dir, out_dir, name):
    """Search the dataset for `name`, print the aspect, show green-box image."""
    matches = find_images(dataset_dir, name)
    if not matches:
        print("\nImage '%s' not found in any Dataset folder!" % name)
        return True

    keep_going = True
    for path in matches:
        image = load_image(path)
        if image is None:
            print("Could not read", path)
            continue
        res = analyse_with_feedback(image, path, load_feedback(out_dir))

        print("\nImage found   :", path)
        print("Dataset folder:", path.parent.name)
        print_result(path.name, res)
        if DEBUG:
            print_debug(res)

        out = annotate(res)                      # image with GREEN box + label
        side = np.hstack([_tag(res["image"], "Original"),
                          _tag(out, "Processed")])
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = out_dir / ("result_%s_%s.png" % (path.parent.name, path.stem))
        save_image(saved, side)
        try:
            print("(window: any key = next, d = debug panel, q/Esc = stop)")
            key = show_window("Original | Processed - %s" % path.stem, side,
                              max_w=1600)
            if key == ord("d"):
                cv2.destroyAllWindows()
                show_window("Debug panel - %s" % path.stem, make_panel(res),
                            max_w=1700)
            cv2.destroyAllWindows()
            if key in (27, ord("q")):
                keep_going = False
        except cv2.error:
            print("(No GUI available - result image saved to %s)" % saved)

        if not keep_going:
            break
        # ---- human in the loop: confirm or correct ----------------------
        new = human_review(image, res, path, out_dir)
        if new is not res:
            print_result(path.name, new)
            side = np.hstack([_tag(new["image"], "Original"),
                              _tag(annotate(new), "Processed (human reviewed)")])
            save_image(saved, side)
            try:
                show_window("Reviewed - %s" % path.stem, side, max_w=1600)
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    return keep_going


def interactive(dataset_dir, out_dir):
    print("\n===================================")
    print("   RAILWAY SIGNAL DETECTION SYSTEM")
    print("===================================")
    print("Dataset:", dataset_dir)
    while True:
        name = input("\nEnter signal image name (example: signal_01), "
                     "'all' for full report, 'q' to quit: ").strip()
        if name.lower() in ("q", "quit", "exit"):
            break
        if not name:
            continue
        if name.lower() == "all":
            run_batch(dataset_dir, out_dir, False, True, review=None)
            continue
        check_one(dataset_dir, out_dir, name)


def make_record(path, actual, res):
    """One report row = exactly the values that are printed."""
    return dict(name=Path(path).name, path=str(path), actual=actual,
                detected=res["category"], **result_fields(res))


def run_batch(dataset_dir, out_dir, show, show_charts=False, review=False):
    """review: True = walk through uncertain images with a human,
    False = only flag them, None = ask."""
    files = list_images(dataset_dir)
    if not files:
        print("No images found in", dataset_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = out_dir / "processed"
    proc_dir.mkdir(exist_ok=True)

    records = []
    flagged = []                                  # (index, path, res)
    fb = load_feedback(out_dir)                   # earlier human decisions
    gui = show
    print("\nProcessing %d images...\n" % len(files))

    for i, path in enumerate(files, 1):
        image = load_image(path)
        actual = folder_to_category(path.parent.name) \
            if path.parent != Path(dataset_dir) else None
        name = path.name

        if image is None:
            print("[%3d] %-28s unreadable -> UNKNOWN" % (i, name))
            records.append(dict(name=name, path=str(path), actual=actual,
                                detected="UNKNOWN", colour="None",
                                category="Unknown", red=0, yellow=0, green=0,
                                yellow_lamps=0, confidence=0,
                                route="NO ROUTE", route_lamps=0,
                                review_status="Needs Review",
                                review_reason="image unreadable",
                                machine="Unknown"))
            continue

        res = analyse_with_feedback(image, path, fb)
        panel = make_panel(res)
        save_image(proc_dir / ("%s_%s.png" % (path.parent.name, path.stem)),
                   panel)

        print("\n[%d/%d]  folder: %s" % (i, len(files), path.parent.name))
        print_result(name, res)
        save_image(proc_dir / ("%s_%s_result.png" % (
            path.parent.name, path.stem)), annotate(res))

        records.append(make_record(path, actual, res))   # same as printed
        if res["review_status"] == "Needs Review":
            flagged.append((len(records) - 1, path, res))

        if gui:
            try:
                key = show_window("Signal %d/%d - any key: next, q: stop"
                                  % (i, len(files)), panel)
                cv2.destroyAllWindows()
                if key in (27, ord("q")):
                    gui = False
            except cv2.error:
                print("(No GUI available - continuing without windows.)")
                gui = False

    # ---- human in the loop: uncertain images --------------------------
    if flagged:
        print("\n" + "-" * 45)
        print("%d image(s) NEED HUMAN REVIEW:" % len(flagged))
        for _, p, r in flagged:
            print("  - %-22s %s" % (p.name, "; ".join(r["review_reasons"])))
        if review is None:
            try:
                review = input("Review them now? [y/N] ").strip().lower() == "y"
            except EOFError:
                review = False
        if review:
            for n, (idx, p, r) in enumerate(flagged, 1):
                image = load_image(p)
                print("\n--- Human review %d/%d ---" % (n, len(flagged)))
                print_result(p.name, r)
                try:
                    side = np.hstack([_tag(r["image"], "Original"),
                                      _tag(annotate(r), "Processed")])
                    show_window("Review %d/%d - %s" % (n, len(flagged), p.name),
                                side, max_w=1600)
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
                new = human_review(image, r, p, out_dir)
                if new is not r:
                    records[idx] = make_record(p, records[idx]["actual"], new)
                    save_image(proc_dir / ("%s_%s_result.png" % (
                        p.parent.name, p.stem)), annotate(new))
        else:
            print("(Not reviewed now. Run with --review, or check them one by "
                  "one in the interactive mode.)")

    df = build_report_df(records)                 # display values (= printed)
    dfu = upper_cats(df)                          # internal, for statistics
    summary = build_summary(dfu)
    stats = build_stats(dfu)
    charts = make_charts(dfu, summary, stats, out_dir)
    summary_d = title_cats(summary, "Category")
    stats_d = title_cats(stats, "Actual Category") if not stats.empty else stats

    xlsx = out_dir / "Signal_Report.xlsx"
    write_excel(df, summary_d, stats_d, charts, xlsx)

    print("\n" + "=" * 45)
    print("TASK 4 - DATA ANALYSIS")
    print("=" * 45)
    print("Total number of images processed :", len(df))
    for c in LABELS:
        print("  %-14s detected: %d" % (c.title(),
                                       int((dfu["Detected Category"] == c).sum())))
    print(summary_d.to_string(index=False))
    if not stats_d.empty:
        print("\n" + stats_d.to_string(index=False))
        unk = int((dfu["Detected Category"] == "UNKNOWN").sum())
        wrong = int((df["Classification Result"] == "Incorrect").sum())
        print("\nIncorrectly classified: %d | Unidentified: %d" % (wrong, unk))
    print("=" * 45)
    n_rev = int((df["Review Status"] == "Needs Review").sum())
    n_hum = int(df["Review Status"].str.startswith("Human").sum())
    print("Human review : %d still need review, %d human-reviewed" % (n_rev, n_hum))
    print("Excel report :", xlsx)
    print("Charts       :", out_dir)
    print("Result images:", proc_dir)

    if (show or show_charts) and GUI:
        for p in charts:
            try:
                cv2.imshow(p.stem, cv2.imread(str(p)))
            except cv2.error:
                break
        try:
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main():
    global DEBUG, GUI
    ap = argparse.ArgumentParser(description="Railway Signal Image Analysis")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET),
                    help="dataset folder (default: ./Dataset)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help="output folder (default: ./Output)")
    ap.add_argument("--image", help="check one image by name and exit")
    ap.add_argument("--debug", action="store_true",
                    help="print the candidate lamps (to tune thresholds)")
    ap.add_argument("--all", action="store_true",
                    help="process the whole dataset and create the report")
    ap.add_argument("--review", action="store_true",
                    help="with --all: walk through uncertain images with a human")
    ap.add_argument("--no-gui", action="store_true",
                    help="never open windows (servers / automated runs)")
    ap.add_argument("--show", action="store_true",
                    help="with --all: display each result window")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(BASE_DIR / "railway_signal.log", encoding="utf-8")
        ]
    )
    DEBUG = args.debug
    env_no_gui = os.environ.get("RAILWAY_NO_GUI", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    GUI = not (args.no_gui or env_no_gui)

    dataset = Path(args.dataset).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    if not dataset.exists() or not dataset.is_dir():
        ap.error("Dataset folder does not exist or is not a directory: %s" % dataset)
    if args.all and args.image:
        ap.error("Use either --all or --image, not both.")

    if args.all:
        run_batch(dataset, out_dir, args.show, review=args.review)
    elif args.image:
        check_one(dataset, out_dir, args.image)
    else:
        interactive(dataset, out_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception:
        logging.basicConfig(level=logging.ERROR, format=LOG_FORMAT)
        LOGGER.exception("Unexpected application error.")
        raise