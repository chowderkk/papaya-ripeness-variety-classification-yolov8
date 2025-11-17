"""
Prediction functions for fruit classification
"""
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ultralytics import YOLO
from config.config import MODEL_PATHS, CONF_THRESHOLD, PREDICTION_IMAGE_SIZE


class FruitPredictor:
    """Main class for fruit classification predictions"""
    
    def __init__(self):
        """Initialize all models"""
        self.variety_model = YOLO(MODEL_PATHS['variety'])
        self.red_lady_ripeness_model = YOLO(MODEL_PATHS['red_lady_ripeness'])
        self.solo_ripeness_model = YOLO(MODEL_PATHS['solo_ripeness'])
        self.quality_model = YOLO(MODEL_PATHS['quality'])
        
    def predict_variety(self, frame):
        """Predict fruit variety from frame"""
        results = self.variety_model.predict(
            source=frame, 
            imgsz=PREDICTION_IMAGE_SIZE, 
            verbose=False
        )[0]
        
        probs = results.probs
        if probs:
            idx = probs.top1
            conf = probs.data[idx].item()
            name = self.variety_model.names[idx]
            if conf >= CONF_THRESHOLD:
                return f"{name} ({conf:.2f})", name
            else:
                return "Null", None
        else:
            return "Null", None
    
    def predict_ripeness_with_model(self, frame, selected_model):
        """Predict ripeness using a specific model"""
        results = selected_model.predict(
            source=frame, 
            imgsz=PREDICTION_IMAGE_SIZE, 
            verbose=False
        )[0]
        
        probs = results.probs
        if probs:
            idx = probs.top1
            conf = probs.data[idx].item()
            name = selected_model.names[idx]
            if conf >= CONF_THRESHOLD:
                return f"{name} ({conf:.2f})"
            else:
                return "Null"
        else:
            return "Null"
    
    def predict_ripeness(self, frame, variety_name):
        """Predict ripeness based on variety"""
        # Select appropriate ripeness model
        selected_model = None
        if variety_name and "red" in variety_name.lower():
            selected_model = self.red_lady_ripeness_model
        elif variety_name and "solo" in variety_name.lower():
            selected_model = self.solo_ripeness_model
        
        if not selected_model:
            return "Null"
        
        results = selected_model.predict(
            source=frame, 
            imgsz=PREDICTION_IMAGE_SIZE, 
            verbose=False
        )[0]
        
        probs = results.probs
        if probs:
            idx = probs.top1
            conf = probs.data[idx].item()
            name = selected_model.names[idx]
            if conf >= CONF_THRESHOLD:
                return f"{name} ({conf:.2f})"
            else:
                return "Null"
        else:
            return "Null"
    
    def predict_quality(self, frame):
        """Predict fruit quality from frame"""
        results = self.quality_model.predict(
            source=frame, 
            imgsz=PREDICTION_IMAGE_SIZE, 
            verbose=False
        )[0]
        
        probs = results.probs
        if probs:
            idx = probs.top1
            conf = probs.data[idx].item()
            name = self.quality_model.names[idx]
            if conf >= CONF_THRESHOLD:
                return f"{name} ({conf:.2f})"
            else:
                return "Null"
        else:
            return "Null"

