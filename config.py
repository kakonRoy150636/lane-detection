# config.py

import numpy as np

# --- Preprocessing ---
GAUSSIAN_KERNEL = (5, 5)
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150

# --- Color Filtering (HLS Space) ---
WHITE_LOWER = [0, 170, 0]
WHITE_UPPER = [255, 255, 255]
YELLOW_LOWER = [10, 0, 100]
YELLOW_UPPER = [40, 255, 255]

# --- Region of Interest (ROI) ---
# Ratios relative to image width/height (0.0 to 1.0)
ROI_BOTTOM_LEFT_X = 0.1
ROI_TOP_LEFT_X = 0.35
ROI_TOP_RIGHT_X = 0.65
ROI_BOTTOM_RIGHT_X = 0.9
ROI_TOP_Y = 0.55

# --- Hough Transform ---
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 30
HOUGH_MIN_LINE_LENGTH = 60
HOUGH_MAX_LINE_GAP = 70

# --- Drawing Settings ---
LANE_LINE_COLOR = (0, 0, 255)  # BGR: RED
CENTER_LINE_COLOR = (0, 255, 0)  # BGR: GREEN
LANE_FILL_COLOR = (0, 255, 0)  # BGR: GREEN
LANE_FILL_ALPHA = 0.2
LINE_THICKNESS = 15
IMAGE_ALPHA = 0.8
LINE_BETA = 1.0

# --- Temporal Smoothing ---
SMOOTHING_FACTOR = 0.25
SLOPE_MIN = 0.3
SLOPE_MAX = 6.0
# Minimum number of Hough segments required per side to accept a new averaged line
MIN_SEGMENTS = 1
# Minimum relative gap (fraction of image width) between left and right bottom x
MIN_LANE_GAP = 0.2

# --- CLAHE (Shadow & Light Handling) ---
# Enable/disable CLAHE preprocessing for varying lighting
USE_CLAHE = False
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_SIZE = (8, 8)

# --- Otsu / Canny options ---
# If True, use Otsu's method to pick Canny thresholds automatically
USE_OTSU = False

# --- Debug Mode ---
# If True, extra intermediate windows/prints are shown (set False for normal run)
DEBUG_MODE = False

# --- Debug Mode ---
DEBUG_MODE = True  # স্ক্রিনে লাইন কেন বাদ পড়ছে দেখতে True করুন, নরমাল ভিডিওর জন্য False করুন

# --- CLAHE (Shadow & Light Handling) ---
USE_CLAHE = True             # ছায়া আর আলোর সমস্যা কমাতে True রাখুন
CLAHE_CLIP_LIMIT = 3.0       # কন্ট্রাস্ট কতটুকু বাড়াবে (2.0 - 4.0 এর মধ্যে রাখুন)
CLAHE_TILE_SIZE = (8, 8)     # গ্রিড সাইজ