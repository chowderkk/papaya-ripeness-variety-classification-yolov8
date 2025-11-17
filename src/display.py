"""
Display and visualization functions
"""
import cv2
import numpy as np
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.config import TARGET_FRAME_WIDTH


def prepare_display_frames(frame, variety_label, ripeness_label, quality_label, 
                          final_variety="", final_ripeness="", final_quality="", 
                          scanning=True):
    """Prepare left and right frames for display"""
    # Frame for variety and ripeness
    left_frame = frame.copy()
    cv2.putText(left_frame, variety_label, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if "Null" not in variety_label:
        cv2.putText(left_frame, ripeness_label, (10, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Frame for quality
    right_frame = frame.copy()
    if "Null" not in variety_label:
        cv2.putText(right_frame, quality_label, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
    
    # Combine frames
    combined_frame = np.hstack((left_frame, right_frame))
    return combined_frame

