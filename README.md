# Fruit Classification System

A real-time fruit classification system that identifies fruit variety, ripeness, and quality using YOLO deep learning models.

## Features

- **Variety Detection**: Identifies fruit variety (e.g., Red Lady, Solo)
- **Ripeness Assessment**: Determines ripeness level based on detected variety
- **Quality Classification**: Evaluates fruit quality
- **Real-time Processing**: Live camera feed with real-time predictions
- **Modular Architecture**: Clean, organized codebase for easy maintenance

## Project Structure

```
.
├── config/
│   └── config.py          # Configuration file (model paths, settings)
├── src/
│   ├── __init__.py
│   ├── main.py            # Main application entry point
│   ├── predictors.py      # Prediction logic
│   └── display.py         # Display and visualization
├── models/                # YOLO model files (.pt)
├── data/                  # Video files and test data
├── tests/                 # Test scripts
├── requirements.txt       # Python dependencies
└── README.md
```

## Setup

### Prerequisites

- Python 3.8 or higher
- Webcam or camera device

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd Code
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
```

3. Activate the virtual environment:
   - Windows:
     ```bash
     .venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source .venv/bin/activate
     ```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

### Model Files

Place your YOLO model files (.pt) in the `models/` directory. The default model files expected are:
- `best variety finalist.pt` - Variety detection model
- `bestRed Lady RipenessFinal.pt` - Red Lady ripeness model
- `solo ripeness.pt` - Solo ripeness model
- `quality.pt` - Quality classification model

**Note**: Update the model paths in `config/config.py` if your model files have different names.

## Usage

### Running the Main Application

From the project root directory:

```bash
python -m src.main
```

Or if you're in the src directory:

```bash
python main.py
```

### Configuration

Edit `config/config.py` to customize:
- Model file paths
- Camera index (default: 1, change to 0 for default camera)
- Confidence threshold
- Scan duration
- Display settings

### Controls

- **'q'**: Quit the application
- **'n'**: Start a new scan (reset predictions)

## Testing

Run the variety model test:

```bash
python tests/test_variety.py
```

Or test with a specific image:

```bash
python tests/test_variety.py path/to/image.jpg
```

## Development

### Code Structure

- **`config/config.py`**: Centralized configuration for all settings
- **`src/predictors.py`**: Contains `FruitPredictor` class with all prediction methods
- **`src/display.py`**: Display and visualization utilities
- **`src/main.py`**: Main application class and entry point

### Adding New Models

1. Place the model file in the `models/` directory
2. Update `config/config.py` with the new model path
3. Modify `src/predictors.py` if new prediction logic is needed

## Requirements

All dependencies are listed in `requirements.txt`. Key libraries include:
- ultralytics (YOLO)
- opencv-python
- numpy
- torch
- torchvision

**Note**: Library versions are locked to ensure compatibility. Do not modify `requirements.txt` unless necessary.

## Troubleshooting

### Camera Not Opening
- Check if the camera index in `config/config.py` is correct (try 0 or 1)
- Ensure no other application is using the camera

### Model Files Not Found
- Verify model files are in the `models/` directory
- Check model paths in `config/config.py`
- Ensure file names match exactly (case-sensitive)

### Import Errors
- Make sure you're running from the project root directory
- Activate the virtual environment
- Install all requirements: `pip install -r requirements.txt`

## License

[Add your license here]

## Contributing

[Add contribution guidelines if applicable]

