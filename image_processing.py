import cv2
import numpy as np

# Step 1: Read image
image_path = "Dataset/Double yellow/signal_01.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

print("Image loaded successfully!")

# Step 2: Select railway signal head
roi = cv2.selectROI("Select Signal Head", image)

x, y, w, h = roi

if w == 0 or h == 0:
    print("No signal region selected!")
    cv2.destroyAllWindows()
    exit()

signal = image[y:y+h, x:x+w]

# Step 3: Convert ROI into HSV
hsv = cv2.cvtColor(signal, cv2.COLOR_BGR2HSV)

# Step 4: Define colour ranges
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([170, 100, 100])
upper_red2 = np.array([179, 255, 255])

lower_yellow = np.array([15, 80, 100])
upper_yellow = np.array([35, 255, 255])

lower_green = np.array([36, 50, 50])
upper_green = np.array([90, 255, 255])

# Step 5: Create colour masks
red1 = cv2.inRange(hsv, lower_red1, upper_red1)
red2 = cv2.inRange(hsv, lower_red2, upper_red2)
red_mask = cv2.bitwise_or(red1, red2)

yellow_mask = cv2.inRange(
    hsv, lower_yellow, upper_yellow
)

green_mask = cv2.inRange(
    hsv, lower_green, upper_green
)

# Step 6: Count colour pixels
red_pixels = cv2.countNonZero(red_mask)
yellow_pixels = cv2.countNonZero(yellow_mask)
green_pixels = cv2.countNonZero(green_mask)

# Step 7: Find separate yellow regions
kernel = np.ones((5, 5), np.uint8)

yellow_clean = cv2.morphologyEx(
    yellow_mask, cv2.MORPH_CLOSE, kernel
)

contours, _ = cv2.findContours(
    yellow_clean,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

yellow_lamps = 0

for contour in contours:
    area = cv2.contourArea(contour)

    if area > 80:
        yellow_lamps += 1


# Step 8: Improved signal classification

MIN_PIXELS = 100

if max(red_pixels, yellow_pixels, green_pixels) < MIN_PIXELS:
    result = "UNKNOWN"

elif yellow_pixels > red_pixels and yellow_pixels > green_pixels:

    if yellow_lamps >= 2:
        result = "DOUBLE YELLOW"
    else:
        result = "YELLOW"

elif red_pixels > yellow_pixels and red_pixels > green_pixels:
    result = "RED"

elif green_pixels > red_pixels and green_pixels > yellow_pixels:
    result = "GREEN"

else:
    result = "UNKNOWN"


# Step 9: Display result
print("-------------------------")
print("Red Pixels:", red_pixels)
print("Yellow Pixels:", yellow_pixels)
print("Green Pixels:", green_pixels)
print("Yellow Regions:", yellow_lamps)
print("-------------------------")

print("CLASSIFIED SIGNAL:", result)

# Step 10: Display selected region
cv2.imshow("Selected Signal", signal)
cv2.imshow("Red Mask", red_mask)
cv2.imshow("Yellow Mask", yellow_clean)
cv2.imshow("Green Mask", green_mask)

cv2.waitKey(0)
cv2.destroyAllWindows()