# VAR Offside Checker


![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-GUI%20Enabled-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KMeans-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An offline, interactive **Video Assistant Referee (VAR) offside analysis tool** for football (soccer) built with **Python, Ultralytics YOLOv8, OpenCV, and scikit-learn**.

Rather than relying on brittle, fully automated real-time pipelines that fail on broadcast camera cuts or crowded penalty boxes, this project takes a **human-in-the-loop** approach. It analyzes short pre-trimmed match clips in two modular stages: automatically isolating the most likely kick-point frame for quick manual verification, then running high-recall player detection, jersey color clustering, and 2-point perspective line calibration to produce an instant **`ONSIDE` / `OFFSIDE`** verdict.

---

## Table of Contents

- [Key Features](#key-features)
- [How the Pipeline Works](#how-the-pipeline-works)
- [Project Structure](#project-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Quick Start & Usage](#quick-start--usage)
- [Interactive Controls](#interactive-controls)
- [Configuration Options](#configuration-options)
- [Troubleshooting](#troubleshooting)
- [Design Decisions & Trade-offs](#design-decisions--trade-offs)
- [Known Limitations & Future Ideas](#known-limitations--future-ideas)
- [License](#license)

---

## Key Features

- **Automated Kick-Point Detection (`pick_frame.py`):** Scans a video clip frame by frame to detect players and the ball, ranking candidate frames where the ball shows a sudden velocity or direction change near a player's foot.
- **Interactive Frame Scrubber:** Review the top candidate frames and step forward/backward by 1 or 5 frames to lock in the exact frame where the pass is made.
- **High-Recall Player Detection (`offside_frame.py`):** Uses `yolov8s.pt` at high resolution (`imgsz=1280`, tuned confidence/IoU thresholds) to reliably detect distant players on wide broadcast camera angles.
- **Green-Pitch Masked Jersey Clustering:** Crops the upper torso of each detected player, strips out background grass pixels in HSV color space, and applies **K-Means clustering** (`n_clusters <= 4`) to separate **Defenders**, **Attackers**, and **Outliers** (Referees / Goalkeepers).
- **2-Point Perspective Line Calibration:** Click two points along any visible vertical pitch marking (such as the 18-yard box edge or 6-yard box edge) to lock the exact perspective angle of the broadcast camera.
- **Interactive Role Reclassification:** Click directly inside any player's bounding box to cycle their classification (`Defender → Attacker → Ref/GK/Ignored`) when shadows, overlapping players, or unusual kits confuse K-Means.
- **Live `ONSIDE` / `OFFSIDE` Verdict:** Continuously measures the horizontal pixel distance between each attacker's **leading bounding-box edge** and the calibrated offside line, highlighting the furthest attacker and printing the exact margin in pixels.
- **On-Screen Legend & HUD:** Displays hotkeys, attacking direction (`L->R` or `R->L`), color-coded swatches, and the live verdict directly inside the OpenCV window.

---

## How the Pipeline Works

The workflow is split into two distinct stages orchestrated by `run_var.py`:

```text
clip.mp4 (short 3–10s match clip)
   │
   ▼
[Stage 1: pick_frame.py]
   ├── Detect players & ball across frames (YOLO)
   ├── Score candidate kick-point frames (ball motion/velocity spikes near players)
   └── Interactive scrubber to confirm exact pass frame
   │
   ▼
sample_frame.jpg (confirmed kick-point frame)
   │
   ▼
[Stage 2: offside_frame.py]
   ├── Detect all players/people (yolov8s.pt, imgsz=1280, conf=0.18, iou=0.6)
   ├── Extract upper-torso HSV colors (masking out green grass)
   ├── Cluster jerseys into Teams + Outliers (K-Means)
   ├── User clicks 2 points on a vertical pitch line to lock camera perspective slope
   └── Interactive loop: slide offside line, reclassify players, toggle teams/direction
   │
   ▼
offside_result.png (annotated frame with offside line, color boxes & verdict)
```

### Geometry & Offside Math

Because broadcast cameras view the pitch at an angle, a vertical pixel line (`x = const`) does not match the ground markings.

1. From the two user-clicked points $p_1(x_1, y_1)$ and $p_2(x_2, y_2)$ along a pitch line (ordered so $y_2 \ge y_1$), the script computes the line's inverse slope:

```math
m = \frac{x_2 - x_1}{y_2 - y_1}
```

2. When you shift the offside line horizontally by `shift_x` pixels, the line's $x$-coordinate at any player's foot level $y$ is:

```math
x_{\text{line}}(y) = (x_1 + s_x) + (y - y_1) \cdot m
```

*(where $s_x$ is `shift_x`)*

3. Each attacker's reference point uses the **leading edge** of their bounding box (`x2` when attacking `L->R`, `x1` when attacking `R->L`) at foot level `y2`. The signed margin is:

```math
\text{margin} = \begin{cases}
x_{\text{ref}} - x_{\text{line}}(y_{\text{ref}}) & \text{if attacking L} \rightarrow \text{R} \\
x_{\text{line}}(y_{\text{ref}}) - x_{\text{ref}} & \text{if attacking R} \rightarrow \text{L}
\end{cases}
```

4. A positive margin (`margin > 0`) flags **`OFFSIDE`**; zero or negative flags **`ONSIDE`**.

---

## Project Structure

```text
var-offside-checker/
├── pick_frame.py       # Stage 1: Video scan, candidate ranking & interactive frame scrubber
├── offside_frame.py    # Stage 2: Player detection, K-Means clustering, line calibration & verdict
├── run_var.py          # Entry-point script that chains Stage 1 -> Stage 2
├── requirements.txt    # Python package dependencies
├── .gitignore          # Excludes model weights (*.pt), videos (*.mp4), caches & temp outputs
└── README.md           # Project documentation
```

---

## Prerequisites & Installation

- **Python 3.8+** (tested on Windows 10/11)
- A desktop environment with GUI support for OpenCV windows (`cv2.imshow`)
- *(Optional)* CUDA-compatible GPU for faster YOLO inference (CPU works fine for single clips and frames)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Nirant07/var-offside-checker.git
   cd var-offside-checker
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add a test clip:**
   Place a short pre-trimmed football clip (ideally 3–10 seconds covering the build-up and pass) in the project root directory and name it `clip.mp4`.

   > **Note:** You do not need to download YOLO weights manually. Ultralytics will automatically download `yolov8s.pt` (~22 MB) and any other required weights on first run.

---

## Quick Start & Usage

### Run the Full Pipeline

```bash
python run_var.py
```

This scans `clip.mp4`, opens the frame scrubber so you can confirm the pass frame (`sample_frame.jpg`), and immediately launches the offside calibration and analysis tool.

### Run Individual Stages

If you already have an extracted kick-point image (`sample_frame.jpg`), you can skip video scanning and run only the offside checker:

```bash
python offside_frame.py
```

Or run only the kick-point frame picker:

```bash
python pick_frame.py
```

---

## Interactive Controls

### 1. Kick-Point Verification Window (`pick_frame.py`)

| Key | Action |
| :--- | :--- |
| `A` / `D` | Step backward / forward **1 frame** |
| `W` / `S` | Step forward / backward **5 frames** |
| `Enter` / `Space` | Confirm current frame, save `sample_frame.jpg`, and proceed |

### 2. Pitch Line Calibration Window (`offside_frame.py`)

- **Left-click 2 points** along a straight vertical pitch line (for example, the 18-yard penalty box edge).
- Press **any key** to lock the perspective slope and enter the main analysis window.

### 3. Main VAR Offside Line Check Window (`offside_frame.py`)

| Control | Action |
| :--- | :--- |
| `A` / `D` | Move the green offside line left / right by **5 pixels** |
| `Q` / `E` | Fine-tune the green offside line left / right by **1 pixel** |
| **Left-click a player box** | Cycle role: `Defender (Cyan-Blue) → Attacker (Red) → Ref/GK/Ignored (Yellow)` |
| `T` | Swap **Defender** and **Attacker** teams |
| `F` | Flip attacking direction between **`L->R`** and **`R->L`** |
| `S` / `Enter` / `Esc` | Save annotated image to `offside_result.png` and exit |

### Color Legend

| Color | Meaning |
| :--- | :--- |
| **Cyan-Blue** | Defender |
| **Red** | Attacker |
| **Yellow** | Referee / Goalkeeper / Ignored |
| **Green Line** | Calibrated movable offside line |
| **Thick Red / Green Box** | Furthest attacking player determining the current verdict |

---

## Configuration Options

At the top of `offside_frame.py`, you can adjust:

- `USE_POSE = False` — Keeps standard `yolov8s.pt` detection enabled by default. Setting this to `True` switches to `yolov8s-pose.pt` to evaluate body keypoints (nose, shoulders, hips, knees, ankles — excluding hands/wrists). On wide broadcast angles where players are small, `yolov8s.pt` usually achieves much higher detection recall.
- `ATTACK_RIGHT = True` — Default attacking direction (`True` for left-to-right, `False` for right-to-left). Can be toggled live with the `F` key.

---

## Troubleshooting

### OpenCV GUI error (`cv2.imshow` is not implemented)
If you previously installed `opencv-python-headless` (common in server or notebook environments), OpenCV windows will fail to open. Replace it with the standard GUI package:

```bash
pip uninstall -y opencv-python-headless opencv-python
pip install opencv-python
```

### Very few players detected
If `USE_POSE = True` is enabled, `yolov8s-pose.pt` tends to drop distant players whose joints aren't clearly resolved. Switch back to `USE_POSE = False` at the top of `offside_frame.py` to use `yolov8s.pt`.

### K-Means swaps teams or mislabels a player in shadow
- Press **`T`** to instantly swap Defenders and Attackers.
- **Click** any mislabeled box to cycle them until their color matches their real team or mark referees/goalkeepers as **Yellow (Ignored)**.

### Pitch line angle feels slightly off
In the 2-point calibration window, pick two points as **far apart vertically** as possible along the same straight pitch line (e.g., top and bottom of the 18-yard box edge) to minimize slope error.

---

## Design Decisions & Trade-offs

- **Offline clip analysis over live streaming:** Focusing on short pre-trimmed clips keeps the codebase clean, avoids real-time FPS bottlenecks, and allows full-resolution (`imgsz=1280`) inference on standard laptops.
- **Manual 2-point calibration over automated Hough line detection:** Classical edge/Hough line detectors frequently latch onto stadium banners, shadows, or advertising boards on broadcast angles. A 2-click manual line takes ~2 seconds and locks accurately to the exact pitch marking every time.
- **Bounding-box leading edge over pose keypoints:** While `yolov8s-pose.pt` was tested for exact shoulder/knee measurement, distant broadcast players are often too small (~40–60 px tall) for reliable skeleton detection, causing missed players. Measuring from the leading edge of `yolov8s.pt` bounding boxes keeps recall high and matches visual perception on tight calls—with the minor caveat that an outstretched arm can slightly overestimate the offside margin.

---

## Known Limitations & Future Ideas

- Perspective tilt is derived from a single 2-point vertical line rather than full 4-point homography / vanishing-point transformation.
- Offside margins are reported in **pixels** rather than real-world centimeters/meters (converting to metric requires calibrating known pitch dimensions such as the 16.5 m penalty box depth).
- Ball detection can drop on heavily compressed or motion-blurred frames; the interactive scrubber in `pick_frame.py` compensates for this.
- Potential future enhancements:
  - Two-stage pose estimation (run `yolov8s.pt` first, crop each player with padding, then run `yolov8s-pose.pt` on each crop) to get skeleton keypoints without losing distant detections.
  - Exportable side-by-side comparison reports or annotated MP4 replay snippets.

---

## License

This project is open source and available under the [MIT License](LICENSE).
