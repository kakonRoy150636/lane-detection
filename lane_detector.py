# lane_detector.py

import cv2
import numpy as np
import config
from image_processing import color_filter, convert_and_blur, region_of_interest, apply_clahe

# আগের ফ্রেমের লাইনের ডাটা মনে রাখার জন্য গ্লোবাল ভ্যারিয়েবল
prev_left_fit = None
prev_right_fit = None

def make_line_coords(image, slope, intercept):
    if slope is None or intercept is None:
        return None
    h, w = image.shape[:2]
    y1 = h                      
    y2 = int(y1 * config.ROI_TOP_Y)          
    if abs(slope) < 1e-3:
        slope = 1e-3 if slope >= 0 else -1e-3
    try:
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
    except Exception:
        return None
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    return [[x1, y1, x2, y2]]

def smooth_lines(current_fit, prev_fit):
    global prev_left_fit, prev_right_fit
    if current_fit is None:
        return prev_fit
    if prev_fit is None:
        return current_fit
    alpha = config.SMOOTHING_FACTOR
    return alpha * current_fit + (1 - alpha) * prev_fit

def average_slope_intercept(image, lines):
    global prev_left_fit, prev_right_fit
    left_fit = []
    right_fit = []
    
    if lines is None:
        left_fit_smooth = smooth_lines(None, prev_left_fit)
        right_fit_smooth = smooth_lines(None, prev_right_fit)
        left_line = make_line_coords(image, left_fit_smooth[0], left_fit_smooth[1]) if left_fit_smooth is not None else None
        right_line = make_line_coords(image, right_fit_smooth[0], right_fit_smooth[1]) if right_fit_smooth is not None else None
        return left_line, right_line
    
    h, w = image.shape[:2]
    center_x = w / 2.0

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        if abs(slope) < config.SLOPE_MIN or abs(slope) > config.SLOPE_MAX:
            continue

        mid_x = (x1 + x2) / 2.0
        length = np.hypot(x2 - x1, y2 - y1)

        if slope < 0 and mid_x < center_x:
            left_fit.append((slope, intercept, length))
        elif slope > 0 and mid_x > center_x:
            right_fit.append((slope, intercept, length))
    
    if len(left_fit) >= config.MIN_SEGMENTS:
        slopes = np.array([f[0] for f in left_fit], dtype=float)
        inters = np.array([f[1] for f in left_fit], dtype=float)
        weights = np.array([f[2] for f in left_fit], dtype=float)
        avg_slope = np.average(slopes, weights=weights)
        avg_intercept = np.average(inters, weights=weights)
        current_left_avg = np.array([avg_slope, avg_intercept])
        prev_left_fit = smooth_lines(current_left_avg, prev_left_fit)

    if len(right_fit) >= config.MIN_SEGMENTS:
        slopes = np.array([f[0] for f in right_fit], dtype=float)
        inters = np.array([f[1] for f in right_fit], dtype=float)
        weights = np.array([f[2] for f in right_fit], dtype=float)
        avg_slope = np.average(slopes, weights=weights)
        avg_intercept = np.average(inters, weights=weights)
        current_right_avg = np.array([avg_slope, avg_intercept])
        prev_right_fit = smooth_lines(current_right_avg, prev_right_fit)

    left_line = None
    right_line = None

    if prev_left_fit is not None:
        arr = np.array(prev_left_fit, dtype=float)
        if np.isfinite(arr).all():
            left_line = make_line_coords(image, float(arr[0]), float(arr[1]))

    if prev_right_fit is not None:
        arr = np.array(prev_right_fit, dtype=float)
        if np.isfinite(arr).all():
            right_line = make_line_coords(image, float(arr[0]), float(arr[1]))
    
    h, w = image.shape[:2]
    center_x = w // 2
    margin = int(w * 0.05)

    if left_line is not None:
        left_x_bottom = left_line[0][0]
        if left_x_bottom > center_x - margin:
            left_line = None

    if right_line is not None:
        right_x_bottom = right_line[0][0]
        if right_x_bottom < center_x + margin:
            right_line = None

    if left_line is not None and right_line is not None:
        left_x_bottom = left_line[0][0]
        right_x_bottom = right_line[0][0]
        min_gap = int(w * config.MIN_LANE_GAP)
        if right_x_bottom - left_x_bottom < min_gap:
            left_slope = float(prev_left_fit[0]) if prev_left_fit is not None else 0.0
            right_slope = float(prev_right_fit[0]) if prev_right_fit is not None else 0.0
            if abs(left_slope) >= abs(right_slope):
                right_line = None
            else:
                left_line = None

    return left_line, right_line


def detect_lanes(image):
    # Step 0: CLAHE (ছায়া ও আলো স্বাভাবিক করা)
    if config.USE_CLAHE:
        image = apply_clahe(image)
        
    # Step 1: Color Filtering
    filtered = color_filter(image)
    
    # Step 2: Convert to Grayscale
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    
    # Step 3: Gaussian Blur + Auto Canny Edge Detection
    edges = convert_and_blur(gray)
    
    # Step 4: Mask the Region of Interest
    masked_edges = region_of_interest(edges)
    
    # Step 5: Hough Transform
    lines = cv2.HoughLinesP(
        masked_edges, 
        config.HOUGH_RHO, 
        config.HOUGH_THETA, 
        config.HOUGH_THRESHOLD, 
        minLineLength=config.HOUGH_MIN_LINE_LENGTH, 
        maxLineGap=config.HOUGH_MAX_LINE_GAP
    )
    
    # ==========================================
    # VISUAL DEBUG MODE
    # ==========================================
    debug_image = image.copy()
    
    if config.DEBUG_MODE and lines is not None:
        h, w = image.shape[:2]
        center_x_debug = w / 2.0
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            if x1 == x2:
                cv2.line(debug_image, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(debug_image, "Vertical", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                continue
                
            slope = (y2 - y1) / (x2 - x1)
            mid_x = (x1 + x2) / 2.0
            
            if abs(slope) < config.SLOPE_MIN:
                cv2.line(debug_image, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(debug_image, "Too Flat", (x1+5, y1+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            elif abs(slope) > config.SLOPE_MAX:
                cv2.line(debug_image, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(debug_image, "Too Steep (X)", (x1+5, y1+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            elif (slope < 0 and mid_x > center_x_debug) or (slope > 0 and mid_x < center_x_debug):
                cv2.line(debug_image, (x1, y1), (x2, y2), (255, 0, 255), 1)
                cv2.putText(debug_image, "Wrong Side", (x1+5, y1+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
            else:
                cv2.line(debug_image, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(debug_image, "Valid", (x1+5, y1+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                
        # Canny Edge ছোট করে স্ক্রিনের কোণায় দেখানো
        edges_small = cv2.resize(edges, (0,0), fx=0.25, fy=0.25)
        edges_colored = cv2.cvtColor(edges_small, cv2.COLOR_GRAY2BGR)
        h_e, w_e = edges_colored.shape[:2]
        debug_image[0:h_e, 0:w_e] = edges_colored
        cv2.putText(debug_image, "Auto Canny Edges", (10, h_e+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Step 6: Average and Extrapolate the lines
    left_line, right_line = average_slope_intercept(image, lines)
    
    # Step 7: Fill the lane area and draw the averaged lines on top
    fill_image = np.zeros_like(image)
    line_image = np.zeros_like(image)

    if left_line is not None and right_line is not None:
        lx1, ly1, lx2, ly2 = left_line[0]
        rx1, ry1, rx2, ry2 = right_line[0]
        lane_polygon = np.array([
            [lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]
        ], dtype=np.int32)
        cv2.fillPoly(fill_image, [lane_polygon], config.LANE_FILL_COLOR)

    if left_line is not None:
        x1, y1, x2, y2 = left_line[0]
        cv2.line(line_image, (x1, y1), (x2, y2), config.LANE_LINE_COLOR, config.LINE_THICKNESS)
    if right_line is not None:
        x1, y1, x2, y2 = right_line[0]
        cv2.line(line_image, (x1, y1), (x2, y2), config.LANE_LINE_COLOR, config.LINE_THICKNESS)

    # Step 8: Overlay
    base_image = debug_image if config.DEBUG_MODE else image
    result = cv2.addWeighted(base_image, 1.0, fill_image, config.LANE_FILL_ALPHA, 0.0)
    result = cv2.addWeighted(result, config.IMAGE_ALPHA, line_image, config.LINE_BETA, 0.0)
    
    return result