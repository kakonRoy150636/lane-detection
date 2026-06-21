
import cv2
from lane_detector import detect_lanes

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}")
        return
        
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        result_frame = detect_lanes(frame)
        cv2.imshow("Lane Detection", result_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # assets folder er vetorer video ta call korar jonno path
    process_video("assets/test_video_2.mp4") 
    
    # Jodi image test koren:
    # process_image("assets/road.jpg")