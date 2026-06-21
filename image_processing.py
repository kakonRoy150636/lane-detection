# image_processing.py

import cv2
import numpy as np
import config

def apply_clahe(image):
    """ছায়া এবং অতিরিক্ত আলোর প্রভাব কমানোর জন্য CLAHE"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_TILE_SIZE)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def color_filter(image):
    """শুধু White এবং Yellow কালার ফিল্টার করে"""
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    white_mask = cv2.inRange(hls, np.array(config.WHITE_LOWER), np.array(config.WHITE_UPPER))
    yellow_mask = cv2.inRange(hls, np.array(config.YELLOW_LOWER), np.array(config.YELLOW_UPPER))
    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
    return cv2.bitwise_and(image, image, mask=combined_mask)

def convert_and_blur(gray_img):
    """Gaussian Blur এবং Otsu's Auto-Canny Edge Detection"""
    blurred = cv2.GaussianBlur(gray_img, config.GAUSSIAN_KERNEL, 0)
    
    # হার্ডকোড ভ্যালুর বদলে অটোমেটিক থ্রেশহোল্ড (ছায়া/আলোতে ম্যাজিকের মতো কাজ করে)
    if config.USE_OTSU:
        otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high_thresh = otsu_thresh
        low_thresh = 0.5 * high_thresh
        edges = cv2.Canny(blurred, low_thresh, high_thresh)
    else:
        edges = cv2.Canny(blurred, config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD)
        
    return edges

def region_of_interest(image):
    """ট্র্যাপিজয়েড শেপ তৈরি করে বাকি অংশ কেটে দেয়"""
    mask = np.zeros_like(image)
    h, w = image.shape[:2]
    polygon = np.array([[
        (int(w * config.ROI_BOTTOM_LEFT_X), h),
        (int(w * config.ROI_TOP_LEFT_X), int(h * config.ROI_TOP_Y)),
        (int(w * config.ROI_TOP_RIGHT_X), int(h * config.ROI_TOP_Y)),
        (int(w * config.ROI_BOTTOM_RIGHT_X), h)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(image, mask)