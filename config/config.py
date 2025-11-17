"""
Configuration file for Fruit Classification System
Modify model paths here to point to your model files
"""
import os

# Base directory for models (relative to project root)
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

# Model file paths
MODEL_PATHS = {
    'variety': os.path.join(MODELS_DIR, 'best variety finalist.pt'),
    'red_lady_ripeness': os.path.join(MODELS_DIR, 'bestRed Lady RipenessFinal.pt'),
    'solo_ripeness': os.path.join(MODELS_DIR, 'solo ripeness.pt'),
    'quality': os.path.join(MODELS_DIR, 'quality.pt'),
}

# Camera settings
CAMERA_INDEX = 0  # Default camera (will try 0, 1, 2 automatically if needed)

# Prediction parameters
CONF_THRESHOLD = 0.5
SCAN_DURATION = 10  # seconds
TARGET_FRAME_WIDTH = 640
PREDICTION_IMAGE_SIZE = 224  # YOLO model input size

# Display settings
WINDOW_NAME = "Fruit Classification"

