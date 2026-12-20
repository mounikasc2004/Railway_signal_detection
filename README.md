# Railway Signal Image Analysis System

Python + OpenCV application that finds the signal head in a railway image,
classifies the aspect as **RED / YELLOW / DOUBLE YELLOW / GREEN / UNKNOWN**,
and produces a statistical report (Excel + charts).

## 1. Requirements

- Python 3.9 or newer
- Packages: `opencv-python`, `numpy`, `pandas`, `matplotlib`, `openpyxl`, `pillow`

```
pip install opencv-python numpy pandas matplotlib openpyxl pillow
```

## 2. Folder structure

```
Railway_Signal_Analysis/
├── railway_signal_analysis.py
├── README.md
├── Dataset/
│   ├── Red/             signal_1.jpg, signal_2.jpg ...
│   ├── Yellow/
│   ├── Double_Yellow/   (or "Double Yellow")
│   ├── Green/
│   └── Unknown/         (optional)
└── Output/              (created automatically)
    ├── Signal_Report.xlsx
    ├── chart_*.png
    └── processed/       (original | HSV | lamps | result with green box)
```

The folder name is the true category. It is used only to mark each result
Correct / Incorrect in the report. Images placed directly in `Dataset/`
are still classified, but are reported as "Not evaluated".

## 3. How to run

**Check one image** (type only the name, no path or extension):

```
python railway_signal_analysis.py
Enter signal image name (example: signal_01): signal_01
```

The program searches every folder in `Dataset/`, prints the result and shows
the image with a green box around the whole signal head and a label:

```
Input: signal_01.jpg
Output:
- Image Name: signal_01.jpg
- Detected Colour: Yellow
- Red Pixel Count: 0
- Yellow Pixel Count: 2410
- Green Pixel Count: 152
- Classification: Double Yellow
- Confidence Score: 100%

>>> signal_01 : DOUBLE YELLOW SIGNAL <<<
```

In the window press any key for the next image, `q` or Esc to close.
`signal_1`, `signal 01` and `SIGNAL_01` all find the same file.

**Process the whole dataset** and create the Excel report and charts:

```
python railway_signal_analysis.py --all
python railway_signal_analysis.py --all --show     # also show every result
```

Typing `all` at the interactive prompt does the same.

Other options: `--dataset <folder>`, `--output <folder>`, `--image <name>`.

## 4. Output

| File | Content |
|---|---|
| `Output/Signal_Report.xlsx` | Sheet *Report* (Image Name, Detected Category, Red/Yellow/Green Pixel Count, Classification Result And Confidence Score), *Summary*, *Statistics*, *Charts* |
| `Output/chart_bar_detected.png` | Bar chart of detected categories |
| `Output/chart_pie_distribution.png` | Percentage distribution |
| `Output/chart_bar_accuracy.png` | Correct / incorrect / unknown per category |
| `Output/chart_confusion_matrix.png` | Actual vs detected |
| `Output/processed/*.png` | Visual results for every image |

## 5. How it works (short)

1. Resize to 800 px width, blur, convert BGR to HSV.
2. Build Red, Yellow and Green masks (HSV ranges).
3. Keep only blobs that look like a **lit lamp**: small, round, very bright and
   surrounded by a **dark housing**. Trees, grass and sky fail this test, so
   nature green is ignored.
4. Group lamps that are stacked vertically and have a similar size.
5. Grow the group to the dark signal head, cut off the mast, and draw the green box.
6. Decide the aspect: any red lamp = RED; otherwise green lamp = GREEN; yellow
   with two lamps = DOUBLE YELLOW; one lamp = YELLOW; no lamp = UNKNOWN.
7. Pixel counts are the colour-range pixels inside the signal box.

## 6. Tuning

If a real photo is missed, adjust the `STRICT` / `RELAXED` dictionaries at the
top of `railway_signal_analysis.py`:

- `core_v`: minimum brightness of a lamp
- `ring_max`: how dark the housing around a lamp must be
- `contrast_min`: lamp brightness minus housing brightness

## 7. Dataset source

Document the source of your images here (search terms, website, dataset link, date).

## 8. Human-in-the-loop review

The machine decides first. When it is unsure, a human confirms or corrects the result.

**An image is flagged "Needs Review" when:** the result is Unknown, the confidence is below 70%,
the signal board was not found around the lamp, or another lamp group of a different colour scored close.

**Single image** (`python railway_signal_analysis.py`): after the result window closes you are asked:

| Input | Action |
|---|---|
| Enter | Accept the result (Human Verified) |
| `c` | Click the lit lamp(s) in the window, then press Enter. The machine re-reads the board from your clicks |
| `1`-`5` | Set the label directly: Red, Yellow, Double Yellow, Green, Unknown |
| `s` | Skip |

**Whole dataset:** `python railway_signal_analysis.py --all --review` walks through the flagged images.
Without `--review` they are only flagged in the report. Typing `all` at the prompt asks whether to review.

**Memory:** every decision is saved in `Output/human_feedback.csv` and applied automatically the next
time the same image is processed. The Excel report has the columns `Machine Category`, `Review Status`
(Auto / Needs Review / Human Verified / Human Corrected) and `Review Reason`. The CSV can later be used
to tune the detection thresholds.

Use `--no-gui` to run without opening windows.
