# 🏎️ Autonomous Lane Detection System

<p align="center">
  <img src="https://img.shields.io/badge/OpenCV-4.x-green.svg" alt="OpenCV">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Status-Completed-success.svg" alt="Status">
</p>

<p>An advanced Computer Vision pipeline built with Python and OpenCV to detect, track, and extrapolate highway lane lines from video streams. This system maintains tracking stability under sudden lighting variations and shadows by utilizing an optimized image preprocessing and temporal tracking framework.</p>

---

## 📂 System Architecture & Components

<table width="100%">
  <tr>
    <th align="left" width="30%">File Name</th>
    <th align="left" width="70%">Core Responsibility</th>
  </tr>
  <tr>
    <td><b><code>main.py</code></b></td>
    <td>System orchestrator. Handles video frame ingestion loop (<code>assets/test_video_2.mp4</code>) and window rendering.</td>
  </tr>
  <tr>
    <td><b><code>lane_detector.py</code></b></td>
    <td>Core lane-tracking pipeline, mathematical slope clustering, and frame-to-frame historical state retention.</td>
  </tr>
  <tr>
    <td><b><code>image_processing.py</code></b></td>
    <td>Low-level pixel transformation layer (CLAHE initialization, HLS masks, Canny edge tuning, and ROI isolation).</td>
  </tr>
  <tr>
    <td><b><code>config.py</code></b></td>
    <td>Centralized hyperparameter control matrix (color bounds, tuning sliders thresholds, and debug switches).</td>
  </tr>
</table>

---

## 🔄 Step-by-Step Working Procedure

Every frame from the video stream passes through a sequential 8-stage pipeline inside `detect_lanes()` to compute the final trajectory overlay:

### 🟩 Step 1: Ambient Light Equalization (CLAHE)
To combat deep shadows and harsh glare, the frame shifts from BGR to the <b>LAB Color Space</b>. <i>Contrast Limited Adaptive Histogram Equalization (CLAHE)</i> is processed exclusively across the <b>L-channel (Lightness)</b> to normalize local brightness metrics before reverting back to BGR.

### 🟨 Step 2: HLS Color Isolation
The image transitions to the <b>HLS (Hue, Lightness, Saturation) space</b> to build color-specific filters independent of luminance changes:
<ul>
  <li><b>White Filter:</b> Extracts high-reflectance features using <code>WHITE_LOWER</code> and <code>WHITE_UPPER</code> ranges.</li>
  <li><b>Yellow Filter:</b> Isolate highway yellow paint signatures via <code>YELLOW_LOWER</code> and <code>YELLOW_UPPER</code> coordinates.</li>
</ul>
Both channels are unified via a bitwise <code>OR</code> logic operation to generate a combined lane mask.

### 🟥 Step 3: Noise Filters & Boundary Edge Extraction
A <b>Gaussian Blur</b> matrix filter smooths out structural high-frequency noise (asphalt grain). Next, the framework extracts structural gradients using <b>Canny Edge Detection</b>. If <code>USE_OTSU</code> is activated, upper and lower gradient triggers are computed automatically based on the frame's pixel distribution histogram.

### 🟦 Step 4: Geometric Region of Interest (ROI) Masking
To prevent visual distractions (trees, vehicles, sky) from corrupting line equations, a proportional trapezoidal spatial mask isolates the driving corridor. Coordinates are dynamically derived from <code>config.py</code> ratios:
<ul>
  <li><b>Horizon Boundary (Top Y Limit):</b> Managed dynamically through the <code>ROI_TOP_Y</code> constant.</li>
</ul>
All pixels residing outside this trapezoidal window boundary are set to zero.

### 🟪 Step 5: Probabilistic Hough Line Transform
The localized edge coordinates are compiled into linear vectors using <code>cv2.HoughLinesP</code>. It aggregates broken edge pieces based on <code>HOUGH_MIN_LINE_LENGTH</code> and <code>HOUGH_MAX_LINE_GAP</code> configurations.

### 🟫 Step 6: Slope/Intercept Clustering & Filter Rejection
Raw vectors are processed via <code>average_slope_intercept()</code>:
<ol>
  <li>The slope ($m$) and intercept ($c$) are verified through $y = m \cdot x + c$.</li>
  <li>Segments with absolute slopes falling outside <code>SLOPE_MIN</code> and <code>SLOPE_MAX</code> are dropped.</li>
  <li>Segments with negative slopes on the left viewport are clustered as the <b>Left Lane</b>; positive slopes on the right viewport form the <b>Right Lane</b>.</li>
</ol>

### ⬛ Step 7: Temporal Line Smoothing
To prevent tracking flickering over broken lane dividers, a recursive low-pass exponential moving average filter tracks historical frame trajectories:

$$\text{Fit}_{\text{smoothed}} = \alpha \cdot \text{Fit}_{\text{current}} + (1 - \alpha) \cdot \text{Fit}_{\text{previous}}$$

Where $\alpha$ equals the defined <code>SMOOTHING_FACTOR</code>. If tracking drops momentarily, historical metrics fill the spatial gap safely.

### ⬜ Step 8: Alpha Blending Overlay
The final calculated lane boundaries are mapped onto a temporary polygon matrix, filled via <code>LANE_FILL_COLOR</code>, and merged onto the source frame using <code>cv2.addWeighted()</code> for a semi-transparent HUD representation.

---

## ⚙️ Visual Telemetry Control Pane (`config.py`)

<p>You can fine-tune algorithmic responses instantly by configuring variables within <code>config.py</code>:</p>

* `DEBUG_MODE = True` — Renders telemetry data, alerts for rejected lines (`Too Flat`, `Wrong Side`), and a mini-edge map window.
* `USE_CLAHE = True` — Activates localized adaptive equalization to neutralize road shadows.
* `SMOOTHING_FACTOR = 0.25` — Sets the frame history reliance multiplier ($\alpha$).

---

## 🚀 Execution Guide

```bash
# Clone and enter directory
git clone [https://github.com/kakonRoy150636/lane-detection.git](https://github.com/kakonRoy150636/lane-detection.git)
cd lane-detection

# Install prerequisites
pip install opencv-python numpy

# Put video file inside assets/test_video_2.mp4 and execute
python main.py

generate the full code based on your style with more updated