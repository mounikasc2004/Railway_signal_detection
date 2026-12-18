
import cv2
import numpy as np
from pathlib import Path

# =====================================
# 1. DATASET PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"

EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

# =====================================
# 2. SEARCH IMAGE IN ALL DATASET FOLDERS
# =====================================

def search_image(image_name):

    if not DATASET_DIR.exists():
        return None, None

    for folder in DATASET_DIR.iterdir():

        if not folder.is_dir():
            continue

        for file in folder.iterdir():

            if (
                file.is_file()
                and file.suffix.lower() in EXTENSIONS
                and file.stem.lower() == image_name.lower()
            ):
                return file, folder.name

    return None, None


# =====================================
# 3. COLOUR MASK GENERATION
# =====================================

def get_colour_masks(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Red colour
    red1 = cv2.inRange(
        hsv, np.array([0, 80, 100]), np.array([10, 255, 255])
    )

    red2 = cv2.inRange(
        hsv, np.array([170, 80, 100]), np.array([179, 255, 255])
    )

    red = cv2.bitwise_or(red1, red2)

    # Yellow colour
    yellow = cv2.inRange(
        hsv, np.array([15, 80, 100]), np.array([39, 255, 255])
    )

    # Green colour
    green = cv2.inRange(
        hsv, np.array([40, 80, 100]), np.array([90, 255, 255])
    )

    # Remove small noise and join nearby lamp pixels
    kernel = np.ones((3, 3), np.uint8)

    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)

    return red, yellow, green


# =====================================
# 4. FIND POSSIBLE ILLUMINATED LAMPS
# =====================================

def find_lamp_contours(mask, image_area):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 8 or area > image_area * 0.005:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)

        if circularity < 0.25:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        valid.append((x, y, w, h, area))

    return valid


# =====================================
# 5. AUTOMATIC SIGNAL HEAD REGION
# =====================================


def detect_signal_region(image, red, yellow, green):

    height, width = image.shape[:2]

    # Find red connected components
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        red, 8
    )

    candidates = []

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        if area < 10 or area > 5000:
            continue

        ratio = w / float(h)

        if not 0.3 <= ratio <= 2.5:
            continue

        # Ignore large rectangular red objects
        candidates.append((y, x, w, h, area))

    if candidates:

        # Select the uppermost compact red component
        candidates.sort(key=lambda item: item[4], reverse=True)

        y, x, w, h, area = candidates[0]

        pad_x = 100
        pad_y = 180

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)

        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        return (x1, y1, x2-x1, y2-y1), True

    print("Warning: No suitable red lamp found.")

    return (0, 0, width, height), False


# =====================================
# 6. COUNT DISTINCT YELLOW LAMPS
# =====================================

def count_yellow_lamps(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    centers = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 8:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter ** 2)

        if circularity < 0.25:
            continue

        M = cv2.moments(contour)

        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        centers.append((cx, cy))

    # Group nearby detections belonging to the same lamp
    centers.sort(key=lambda point: point[1])

    unique_centers = []

    for center in centers:

        if not any(
            abs(center[0] - old[0]) < 25
            and abs(center[1] - old[1]) < 25
            for old in unique_centers
        ):
            unique_centers.append(center)

    return len(unique_centers)


# =====================================
# 7. DETECT SIGNAL ASPECT
# =====================================



def detect_aspect(roi):

    red, yellow, green = get_colour_masks(roi)

    red_pixels = cv2.countNonZero(red)
    yellow_pixels = cv2.countNonZero(yellow)
    green_pixels = cv2.countNonZero(green)

    print("\nColour pixel counts:")
    print("Red:", red_pixels)
    print("Yellow:", yellow_pixels)
    print("Green:", green_pixels)

    # Give priority to the red lamp
    if red_pixels >= 50:
        return "RED"

    # Green detection
    if green_pixels >= 500:
        return "GREEN"

    # Yellow detection
    if yellow_pixels >= 500:

        yellow_count = count_yellow_lamps(yellow)

        print("Yellow contours:", yellow_count)

        if yellow_count >= 2:
            return "DOUBLE YELLOW"

        elif yellow_count == 1:
            return "YELLOW"

    return "UNKNOWN"



# =====================================
# 8. MAIN PROGRAM
# =====================================

def main():

    print("\n===================================")
    print("   RAILWAY SIGNAL DETECTION SYSTEM")
    print("===================================")

    image_name = input(
        "\nEnter signal image name (example: signal_01): "
    ).strip()

    image_name = Path(image_name).stem

    image_path, true_folder = search_image(image_name)

    if image_path is None:

        print("\nImage not found in Dataset folders!")
        return

    print("\nImage found:", image_path)
    print("Dataset folder:", true_folder)

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error reading image!")
        return

    # Generate colour masks on the full image
    red, yellow, green = get_colour_masks(image)

    # Automatically estimate signal head region
    box, board_found = detect_signal_region(
        image, red, yellow, green
    )

    x, y, w, h = box

    print("Signal region detected:", board_found)

    # Crop signal region
    roi = image[y:y+h, x:x+w]

    # Predict signal aspect
    predicted = detect_aspect(roi)

    print("\n>>>", image_name, ":", predicted, "SIGNAL <<<")

    # Draw bounding box
    output = image.copy()

    cv2.rectangle(
        output,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        3
    )

    # Add label
    cv2.putText(
        output,
        predicted + " SIGNAL",
        (max(10, x), max(30, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    # Display result
    cv2.imshow("Railway Signal Detection", output)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
