"""
Main application for Fruit Classification System
"""
import cv2
import time
import threading
from collections import Counter
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predictors import FruitPredictor
from src.display import prepare_display_frames
from config.config import (
    CAMERA_INDEX, 
    SCAN_DURATION, 
    PREDICTION_IMAGE_SIZE,
    WINDOW_NAME
)


class FruitClassificationApp:
    """Main application class"""
    
    def __init__(self):
        """Initialize the application"""
        self.predictor = FruitPredictor()
        
        # Try to open camera, try multiple indices if needed
        self.cap = None
        camera_indices = [CAMERA_INDEX, 0, 1, 2]  # Try configured index first, then 0, 1, 2
        
        for cam_idx in camera_indices:
            self.cap = cv2.VideoCapture(cam_idx)
            if self.cap.isOpened():
                print(f"Camera opened successfully on index {cam_idx}")
                break
        
        if not self.cap or not self.cap.isOpened():
            print(f"Error: Cannot open camera. Tried indices: {camera_indices}")
            print("Please check your camera connection and update CAMERA_INDEX in config/config.py")
            exit()
        
        # Tracking predictions
        self.variety_preds = []
        self.ripeness_preds = []
        self.quality_preds = []
        self.scanning = True
        self.start_time = time.time()
        
        # Final results
        self.final_variety = ""
        self.final_ripeness = ""
        self.final_quality = ""
        
        # Display labels
        self.variety_label = "Variety: ..."
        self.ripeness_label = "Ripeness: ..."
        self.quality_label = "Quality: ..."
    
    def reset_scan(self):
        """Reset for a new scan"""
        self.scanning = True
        self.start_time = time.time()
        self.variety_preds.clear()
        self.ripeness_preds.clear()
        self.quality_preds.clear()
        self.variety_label = "Variety: ..."
        self.ripeness_label = "Ripeness: ..."
        self.quality_label = "Quality: ..."
        self.final_variety = ""
        self.final_ripeness = ""
        self.final_quality = ""
    
    def process_predictions(self, frame):
        """Process predictions for current frame"""
        if self.scanning:
            # Predict variety first
            def predict_variety_thread():
                label, name = self.predictor.predict_variety(frame)
                self.variety_preds.append(label)
                self.variety_label = f"Variety: {label}"
            
            t1 = threading.Thread(target=predict_variety_thread)
            t1.start()
            t1.join()
            
            # Only continue if variety is not null
            if len(self.variety_preds) >= 3:
                most_common_variety = Counter(self.variety_preds).most_common(1)[0][0]
                
                if "Null" not in most_common_variety:
                    # Choose ripeness model based on full variety label (like model01.py)
                    selected_model = None
                    if "red" in most_common_variety.lower():
                        selected_model = self.predictor.red_lady_ripeness_model
                    elif "solo" in most_common_variety.lower():
                        selected_model = self.predictor.solo_ripeness_model
                    
                    # Run ripeness and quality prediction in parallel (every frame)
                    if selected_model:
                        def predict_ripeness_thread():
                            ripeness_label = self.predictor.predict_ripeness_with_model(frame, selected_model)
                            self.ripeness_preds.append(ripeness_label)
                            self.ripeness_label = f"Ripeness: {ripeness_label}"
                        
                        def predict_quality_thread():
                            quality_label = self.predictor.predict_quality(frame)
                            self.quality_preds.append(quality_label)
                            self.quality_label = f"Quality: {quality_label}"
                        
                        t2 = threading.Thread(target=predict_ripeness_thread)
                        t3 = threading.Thread(target=predict_quality_thread)
                        t2.start()
                        t3.start()
                        t2.join()
                        t3.join()
                    else:
                        # If no ripeness model selected, still run quality prediction
                        def predict_quality_thread():
                            quality_label = self.predictor.predict_quality(frame)
                            self.quality_preds.append(quality_label)
                            self.quality_label = f"Quality: {quality_label}"
                        
                        t3 = threading.Thread(target=predict_quality_thread)
                        t3.start()
                        t3.join()
            
            # Stop scanning after duration
            if time.time() - self.start_time >= SCAN_DURATION:
                self.scanning = False
    
    def run(self):
        """Main application loop"""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Process predictions
            self.process_predictions(frame)
            
            # Prepare and display frames
            combined_frame = prepare_display_frames(
                frame,
                self.variety_label,
                self.ripeness_label,
                self.quality_label,
                scanning=self.scanning
            )
            
            cv2.imshow(WINDOW_NAME, combined_frame)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('n'):
                # Reset for new scan
                self.reset_scan()
        
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = FruitClassificationApp()
    app.run()

