"""
Test script for variety model
"""
import cv2
import numpy as np
import sys
import os
from ultralytics import YOLO

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.config import MODEL_PATHS


def test_variety_model(image_path=None):
    """Test the variety model with webcam or image file"""
    # Load the model
    print("Loading variety model...")
    model_path = MODEL_PATHS['variety']
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please check the model path in config/config.py")
        return
    
    model = YOLO(model_path)
    
    if image_path:
        # Test with a specific image
        if not os.path.exists(image_path):
            print(f"Error: Image file {image_path} not found")
            return
        
        # Load and process the image
        print(f"Testing image: {image_path}")
        results = model.predict(source=image_path, imgsz=224, verbose=False)[0]
    else:
        # If no image provided, use webcam for testing
        print("No image provided. Opening webcam...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break
            
            # Run prediction
            results = model.predict(source=frame, imgsz=224, verbose=False)[0]
            
            # Get prediction results
            if results.probs:
                idx = results.probs.top1
                conf = results.probs.data[idx].item()
                name = model.names[idx]
                pred_text = f"Prediction: {name} ({conf:.2f})"
            else:
                pred_text = "No prediction"
            
            # Display results
            cv2.putText(frame, pred_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
            cv2.imshow('Variety Test', frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return

    # Process results for single image
    if results.probs:
        # Get top 3 predictions
        probs = results.probs.data.softmax(0)
        top3_vals, top3_indices = probs.topk(3)
        
        print("\nTop 3 Predictions:")
        for i in range(3):
            name = model.names[top3_indices[i].item()]
            confidence = top3_vals[i].item()
            print(f"{i+1}. {name}: {confidence:.2%}")
    else:
        print("No predictions made")


if __name__ == "__main__":
    import sys
    # You can provide an image path as argument, or it will use webcam
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    test_variety_model(image_path)

