# Railway Signal Detection

Railway Signalling Image Analysis System in Python + OpenCV.

## Features
- Auto detect signal board ROI, no manual selection
- Classify RED, YELLOW, DOUBLE YELLOW, GREEN, UNKNOWN
- Double Yellow detected by counting 2 yellow lights, not pixels
- Ignore nature using bright HSV (S>150, V>150)
- Works for 92 images

## How to Run
python image_processing.py
Enter image name: signal_01

## Output
>>> signal_01 : DOUBLE YELLOW SIGNAL <<<

## Repo
https://github.com/mounikasc2004/Railway_signal_detection