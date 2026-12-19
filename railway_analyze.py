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
import math
import re
import sys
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
RELAXED = dict(s_min=60, v_min=150, core_v=180, ring_max=150,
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
    if "unknown" in key:
        return "UNKNOWN"
    return None


def list_images(dataset_dir):
    files = [p for p in Path(dataset_dir).rglob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONS]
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
    """cv2.imread replacement that also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def resize_standard(image):
    h, w = image.shape[:2]
    scale = STD_WIDTH / float(w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (STD_WIDTH, max(1, int(round(h * scale)))),
                      interpolation=interp)


# =====================================================================
# 3. COLOUR MASKS (HSV)
# =====================================================================
def colour_masks(hsv, s_min, v_min):
    def rng(h1, h2):
        return cv2.inRange(hsv, np.array([h1, s_min, v_min]),
                           np.array([h2, 255, 255]))

    red = cv2.bitwise_or(rng(0, 11), rng(165, 179))
    yellow = rng(12, 35)
    green = rng(40, 100)
    return {"red": red, "yellow": yellow, "green": green}


# =====================================================================
# 4. LAMP DETECTION (small + round + bright + dark surround)
# =====================================================================
def extract_lamps(hsv, colour, mask, P):
    h_img, w_img = mask.shape
    v_chan = hsv[:, :, 2]

    # join the halo and the over-exposed (whitish) lamp centre
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    max_r = 0.05 * max(h_img, w_img)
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
        pad = int(2.4 * r) + 2
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        x1, y1 = min(w_img, int(cx) + pad), min(h_img, int(cy) + pad)
        vc = v_chan[y0:y1, x0:x1]

        blob = np.zeros(vc.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1, offset=(-x0, -y0))
        if cv2.countNonZero(blob) == 0:
            continue
        core = float(np.percentile(vc[blob > 0], 90))

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = (dist > 1.3 * r) & (dist <= 2.2 * r)
        if ring.sum() < 8:
            continue
        # 35th percentile: the dark housing must cover at least ~1/3 of the ring
        ring_med = float(np.percentile(vc[ring], 35))
        contrast = core - ring_med

        # ---- nature / background rejection --------------------------
        if core < P["core_v"]:
            continue
        if ring_med > P["ring_max"] or contrast < P["contrast_min"]:
            continue

        lamps.append(dict(colour=colour, cx=cx, cy=cy, r=r, area=area,
                          contrast=contrast, ring_med=ring_med, contour=c))
    return lamps


def find_lamps(hsv, P):
    masks = colour_masks(hsv, P["s_min"], P["v_min"])
    lamps = []
    for colour, mask in masks.items():
        lamps += extract_lamps(hsv, colour, mask, P)

    # remove duplicate detections of the same lamp (same colour)
    lamps.sort(key=lambda l: l["area"], reverse=True)
    unique = []
    for l in lamps:
        dup = any(u["colour"] == l["colour"] and
                  math.hypot(u["cx"] - l["cx"], u["cy"] - l["cy"])
                  < 0.6 * (u["r"] + l["r"]) for u in unique)
        if not dup:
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
        score = sum(l["contrast"] for l in members)
        if score > best_score:
            best, best_score = members, score
    return best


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
        return fallback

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
        return fallback
    comp = np.isin(labels, list(ids))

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
        return fallback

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
        return fallback
    return x1, y1, w, h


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
                  yellow_lamps=0, confidence=0.0, roi=None, lamps=[],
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
        confidence = 0.0
    else:
        total = sum(counts.values())
        dominance = counts[dominant] / float(total) if total else 0
        contrast = np.mean([l["contrast"] for l in members])
        confidence = 100.0 * (0.6 * dominance
                              + 0.4 * min(1.0, contrast / 160.0))

    if hsv is not None:
        roi = refine_roi(members, hsv)
        counts = pixel_counts(hsv, roi)      # colour pixels inside the box
    else:
        roi = roi_from_lamps(members, shape)

    result.update(category=category, red=counts["red"],
                  yellow=counts["yellow"], green=counts["green"],
                  yellow_lamps=lamp_count["yellow"],
                  confidence=round(confidence, 1),
                  roi=roi, lamps=members)
    return result


def normalize_image(image):
    # 1. Resize already done, now fix brightness / contrast
    # Convert to LAB - L = brightness
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # CLAHE - makes dark and bright images look same
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # 2. Normalize to 0-255 range - same contrast for all
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    return image

def analyse_image(image):
    img = resize_standard(image)
    img = normalize_image(img)  # <-- NEW: Manager asked - Normalize First
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    members = []
    for P in (STRICT, RELAXED):
        members = best_cluster(find_lamps(hsv, P))
        if members:
            break
    res = classify(members, img.shape, hsv)
    res["image"] = img
    res["hsv"] = hsv
    return res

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
              tag(hsv_view, "HSV (blurred)"),
              tag(res["lamp_mask"], "Detected lamps"),
              tag(annotate(res), "Result")]
    return np.hstack(panels)


def show_window(title, img, max_w=1600):
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)))
    cv2.imshow(title, img)
    return cv2.waitKey(0) & 0xFF


# =====================================================================
# 8. REPORT, STATISTICS, CHARTS
# =====================================================================
def build_report_df(records):
    rows = []
    for r in records:
        actual, det, conf = r["actual"], r["detected"], r["confidence"]
        if actual == "UNKNOWN":
            verdict = ("Correct (%.0f%%)" % conf) if det == "UNKNOWN" \
                else "Incorrect (%.0f%%)" % conf
        elif det == "UNKNOWN":
            verdict = "Unknown"
        elif actual is None:
            verdict = "Not evaluated (%.0f%%)" % conf
        elif det == actual:
            verdict = "Correct (%.0f%%)" % conf
        else:
            verdict = "Incorrect (%.0f%%)" % conf
        rows.append({
            "Image Name": r["name"],
            "Actual Category": actual or "N/A",
            "Detected Category": det,
            "Red Pixel Count": r["red"],
            "Yellow Pixel Count": r["yellow"],
            "Green Pixel Count": r["green"],
            "Yellow Lamps Found": r["yellow_lamps"],
            "Confidence Score (%)": conf,
            "Classification Result And Confidence Score": verdict,
        })
    return pd.DataFrame(rows)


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


def print_result(image_name, res):
    """Per-image output exactly as required by the challenge document."""
    cat = res["category"]
    print("\nInput: %s" % image_name)
    print("Output:")
    print("- Image Name: %s" % image_name)
    print("- Detected Colour: %s" % DETECTED_COLOUR[cat])
    print("- Red Pixel Count: %d" % res["red"])
    print("- Yellow Pixel Count: %d" % res["yellow"])
    print("- Green Pixel Count: %d" % res["green"])
    print("- Classification: %s" % cat.title())
    print("- Confidence Score: %.0f%%" % res["confidence"])
    label = cat + " SIGNAL" if cat != "UNKNOWN" else "UNKNOWN"
    print("\n>>> %s : %s <<<" % (Path(image_name).stem, label))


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
        res = analyse_image(image)
        label = res["category"] + " SIGNAL" \
            if res["category"] != "UNKNOWN" else "UNKNOWN (unable to identify)"

        print("\nImage found   :", path)
        print("Dataset folder:", path.parent.name)
        print_result(path.name, res)

        out = annotate(res)                      # image with GREEN box + label
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = out_dir / ("result_%s_%s.png" % (path.parent.name, path.stem))
        cv2.imwrite(str(saved), out)
        try:
            key = show_window("Railway Signal Detection - %s (press any key)"
                              % path.stem, out, max_w=1200)
            cv2.destroyAllWindows()
            if key in (27, ord("q")):
                keep_going = False
        except cv2.error:
            print("(No GUI available - result image saved to %s)" % saved)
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
            run_batch(dataset_dir, out_dir, False)
            continue
        check_one(dataset_dir, out_dir, name)


def run_batch(dataset_dir, out_dir, show):
    files = list_images(dataset_dir)
    if not files:
        print("No images found in", dataset_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = out_dir / "processed"
    proc_dir.mkdir(exist_ok=True)

    records = []
    gui = show
    print("\nProcessing %d images...\n" % len(files))

    for i, path in enumerate(files, 1):
        image = load_image(path)
        actual = folder_to_category(path.parent.name) \
            if path.parent != Path(dataset_dir) else None
        name = path.name

        if image is None:
            print("[%3d] %-28s unreadable -> UNKNOWN" % (i, name))
            records.append(dict(name=name, actual=actual, detected="UNKNOWN",
                                red=0, yellow=0, green=0, yellow_lamps=0,
                                confidence=0.0))
            continue

        res = analyse_image(image)
        panel = make_panel(res)
        cv2.imwrite(str(proc_dir / ("%s_%s.png" % (path.parent.name, path.stem))),
                    panel)

        print("\n[%d/%d]  folder: %s" % (i, len(files), path.parent.name))
        print_result(name, res)
        cv2.imwrite(str(proc_dir / ("%s_%s_result.png" % (path.parent.name,
                                                          path.stem))),
                    annotate(res))

        records.append(dict(name=name, actual=actual,
                            detected=res["category"], red=res["red"],
                            yellow=res["yellow"], green=res["green"],
                            yellow_lamps=res["yellow_lamps"],
                            confidence=res["confidence"]))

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

    df = build_report_df(records)
    summary = build_summary(df)
    stats = build_stats(df)
    charts = make_charts(df, summary, stats, out_dir)

    xlsx = out_dir / "Signal_Report.xlsx"
    write_excel(df, summary, stats, charts, xlsx)

    print("\n" + "=" * 45)
    print(summary.to_string(index=False))
    if not stats.empty:
        print("\n" + stats.to_string(index=False))
        unk = int((df["Detected Category"] == "UNKNOWN").sum())
        wrong = int(df["Classification Result And Confidence Score"]
                    .str.startswith("Incorrect").sum())
        print("\nIncorrectly classified: %d | Unidentified: %d" % (wrong, unk))
    print("=" * 45)
    print("Excel report :", xlsx)
    print("Charts       :", out_dir)
    print("Result images:", proc_dir)

    if show:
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
    ap = argparse.ArgumentParser(description="Railway Signal Image Analysis")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET),
                    help="dataset folder (default: ./Dataset)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help="output folder (default: ./Output)")
    ap.add_argument("--image", help="check one image by name and exit")
    ap.add_argument("--all", action="store_true",
                    help="process the whole dataset and create the report")
    ap.add_argument("--show", action="store_true",
                    help="with --all: display each result window")
    args = ap.parse_args()

    dataset, out_dir = Path(args.dataset), Path(args.output)
    if not dataset.exists():
        print("Dataset folder not found:", dataset)
        sys.exit(1)

    if args.all:
        run_batch(dataset, out_dir, args.show)
    elif args.image:
        check_one(dataset, out_dir, args.image)
    else:
        interactive(dataset, out_dir)


if __name__ == "__main__":
    main()