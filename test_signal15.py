
import cv2

image = cv2.imread("Dataset/Red/signal_15.jpg")

if image is None:
    print("Image not found!")
    exit()

# Signal head region for this test image
x1, y1, x2, y2 = 610, 375, 750, 680
signal = image[y1:y2, x1:x2]

# Convert to HSV
hsv = cv2.cvtColor(signal, cv2.COLOR_BGR2HSV)

# Detect red colour
red1 = cv2.inRange(hsv, (0, 100, 80), (10, 255, 255))
red2 = cv2.inRange(hsv, (170, 100, 80), (180, 255, 255))
red_mask = cv2.bitwise_or(red1, red2)

# Detect yellow colour
yellow_mask = cv2.inRange(
    hsv, (15, 80, 80), (40, 255, 255)
)

red_pixels = cv2.countNonZero(red_mask)
yellow_pixels = cv2.countNonZero(yellow_mask)

if red_pixels > yellow_pixels:
    aspect = "RED SIGNAL"
else:
    aspect = "UNKNOWN SIGNAL"

print(f">>> signal_15 : {aspect} <<<")

# Draw green box and label
cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)

cv2.putText(
    image,
    aspect,
    (x1, y1 - 15),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.imshow("Railway Signal Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
