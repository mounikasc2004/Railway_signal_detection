
import cv2
import numpy as np
import os
import csv
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Support spaces and underscores in folder names
LABEL_MAP = {
    "red": "RED",
    "yellow": "YELLOW",
    "doubleyellow": "DOUBLE YELLOW",
    "green": "GREEN",
    "unknown": "UNKNOWN"
}

# ==========================================
# 2. HSV COLOUR RANGES
# ==========================================

# OpenCV HSV hue range: 0 to 179

RED_LOWER_1 = np.array([0, 151, 151])
RED_UPPER_1 = np.array([10, 255, 255])

RED_LOWER_2 = np.array([170, 151, 151])
RED_UPPER_2 = np.array([179, 255, 255])

YELLOW_LOWER = np.array([15, 151, 151])
YELLOW_UPPER = np.array([35, 255, 255])

GREEN_LOWER = np.array([36, 151, 151])
GREEN_UPPER = np.array([90, 255, 255])

# ==========================================
# 3. MORPHOLOGICAL KERNEL
# ==========================================

KERNEL = np.ones((7, 7), np.uint8)

# ==========================================
# 4. AUTOMATIC SIGNAL BOARD DETECTION
# ==========================================


def detect_signal_board(image):

    height, width = image.shape[:2]

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges
    edges = cv2.Canny(blurred, 30, 100)

    # Close broken edges
    kernel = np.ones((7, 7), np.uint8)

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Find external contours
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < height * width * 0.005:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w == 0 or h == 0:
            continue

        aspect_ratio = w / float(h)

        # Railway signal board is generally vertically oriented
        if not (0.20 <= aspect_ratio <= 1.5):
            continue

        rectangularity = area / float(w * h)

        if rectangularity < 0.45:
            continue

        candidates.append((area, x, y, w, h))

    if not candidates:

        print("ROI detection failed - using full image")

        return image.copy(), (0, 0, width, height), False

    # Select largest qualifying rectangle
    candidates.sort(reverse=True)

    area, x, y, w, h = candidates[0]

    # Add padding
    pad_x = int(w * 0.05)
    pad_y = int(h * 0.05)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    roi = image[y1:y2, x1:x2]

    return roi, (x1, y1, x2-x1, y2-y1), True



# ==========================================
# 5. CREATE COLOUR MASKS
# ==========================================

def create_masks(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(
        hsv, RED_LOWER_1, RED_UPPER_1
    )

    red2 = cv2.inRange(
        hsv, RED_LOWER_2, RED_UPPER_2
    )

    red_mask = cv2.bitwise_or(red1, red2)

    yellow_mask = cv2.inRange(
        hsv, YELLOW_LOWER, YELLOW_UPPER
    )

    green_mask = cv2.inRange(
        hsv, GREEN_LOWER, GREEN_UPPER
    )

    # Remove small noise using 7x7 opening
    red_mask = cv2.morphologyEx(
        red_mask, cv2.MORPH_OPEN, KERNEL
    )

    yellow_mask = cv2.morphologyEx(
        yellow_mask, cv2.MORPH_OPEN, KERNEL
    )

    green_mask = cv2.morphologyEx(
        green_mask, cv2.MORPH_OPEN, KERNEL
    )

    return red_mask, yellow_mask, green_mask


# ==========================================
# 6. COUNT CIRCULAR LAMP CONTOURS
# ==========================================

def count_lamp_contours(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = []

    for contour in contours:

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        # Circularity formula
        circularity = (
            4 * np.pi * area
        ) / (perimeter * perimeter)

        # Required contour filters
        if area > 500 and circularity > 0.6:

            valid_contours.append(contour)

    return valid_contours


# ==========================================
# 7. CLASSIFY RAILWAY SIGNAL
# ==========================================

def classify_signal(red_count, yellow_count, green_count):

    active_colours = sum([
        red_count > 0,
        yellow_count > 0,
        green_count > 0
    ])

    # No illuminated lamp
    if active_colours == 0:
        return "UNKNOWN"

    # More than one colour detected
    if active_colours > 1:
        return "UNKNOWN"

    # Red signal
    if red_count > 0:
        return "RED"

    # Yellow signal logic
    if yellow_count == 1:
        return "YELLOW"

    elif yellow_count == 2:
        return "DOUBLE YELLOW"

    else:
        return "UNKNOWN"

    # Green signal
    if green_count > 0:
        return "GREEN"


# ==========================================
# 8. PROCESS ONE IMAGE
# ==========================================

def process_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path)
        return None, "UNKNOWN"

    # Automatic ROI
    roi, board_box, board_found = detect_signal_board(image)

    # Create HSV masks
    red_mask, yellow_mask, green_mask = create_masks(roi)

    # Count circular lamp contours
    red_contours = count_lamp_contours(red_mask)

    yellow_contours = count_lamp_contours(yellow_mask)

    green_contours = count_lamp_contours(green_mask)

    red_count = len(red_contours)
    yellow_count = len(yellow_contours)
    green_count = len(green_contours)

    # Classify signal
    predicted = classify_signal(
        red_count,
        yellow_count,
        green_count
    )

    # Print individual counts
    print("\nImage:", image_path.name)

    print("Red contours:", red_count)
    print("Yellow contours:", yellow_count)
    print("Green contours:", green_count)

    print("Predicted signal:", predicted)

    # ======================================
    # 9. ANNOTATE OUTPUT IMAGE
    # ======================================

    output_image = image.copy()

    x, y, w, h = board_box

    # Draw detected board
    board_colour = (0, 255, 0) if board_found else (0, 165, 255)

    cv2.rectangle(
        output_image,
        (x, y),
        (x + w, y + h),
        board_colour,
        3
    )

    # Draw detected circular contours
    for contour in red_contours:

        contour = contour + np.array([[[x, y]]])

        cv2.drawContours(
            output_image, [contour], -1, (0, 0, 255), 2
        )

    for contour in yellow_contours:

        contour = contour + np.array([[[x, y]]])

        cv2.drawContours(
            output_image, [contour], -1, (0, 255, 255), 2
        )

    for contour in green_contours:

        contour = contour + np.array([[[x, y]]])

        cv2.drawContours(
            output_image, [contour], -1, (0, 255, 0), 2
        )

    # Display prediction
    cv2.putText(
        output_image,
        "Prediction: " + predicted,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return output_image, predicted


# ==========================================
# 10. PROCESS ALL DATASET FOLDERS
# ==========================================

def main():

    results = []

    total_images = 0
    correct_images = 0
    processed_images = 0

    valid_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp"
    }

    print("===================================")
    print("RAILWAY SIGNAL DETECTION STARTED")
    print("===================================")

    for folder in DATASET_DIR.iterdir():

        if not folder.is_dir():
            continue

        # Normalize folder names
        folder_key = folder.name.lower().replace(
            " ", ""
        ).replace("_", "")

        true_label = LABEL_MAP.get(folder_key)

        if true_label is None:
            print("Skipping unknown folder:", folder.name)
            continue

        # Create separate output folder
        folder_output = OUTPUT_DIR / folder.name
        folder_output.mkdir(parents=True, exist_ok=True)

        for image_path in folder.iterdir():

            if image_path.suffix.lower() not in valid_extensions:
                continue

            total_images += 1

            output_image, predicted = process_image(image_path)

            if output_image is None:

                results.append([
                    image_path.name,
                    true_label,
                    "UNKNOWN",
                    "UNREADABLE"
                ])

                continue

            processed_images += 1

            status = (
                "Correct"
                if true_label == predicted
                else "Incorrect"
            )

            if status == "Correct":
                correct_images += 1

            # Save annotated image
            save_path = folder_output / (
                image_path.stem + "_result.jpg"
            )

            cv2.imwrite(
                str(save_path),
                output_image
            )

            results.append([
                image_path.name,
                true_label,
                predicted,
                status
            ])

    # ======================================
    # 11. SAVE CSV REPORT
    # ======================================

    csv_path = OUTPUT_DIR / "results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image",
            "True_Label",
            "Predicted",
            "Status"
        ])

        writer.writerows(results)

    # ======================================
    # 12. CALCULATE ACCURACY
    # ======================================

    accuracy = (
        correct_images / processed_images * 100
        if processed_images > 0
        else 0
    )

    print("\n===================================")
    print("RAILWAY SIGNAL DETECTION COMPLETED")
    print("===================================")

    print("Total Images:", total_images)
    print("Processed Images:", processed_images)
    print("Correct Predictions:", correct_images)
    print("Incorrect Predictions:", processed_images - correct_images)

    print("Accuracy: {:.2f}%".format(accuracy))

    print("\nCSV Report Saved:", csv_path)
    print("Output Images Saved:", OUTPUT_DIR)


# ==========================================
# 13. RUN PROJECT
# ==========================================

if __name__ == "__main__":
    main()
