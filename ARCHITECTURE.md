# Architecture Overview

## Code Organization

The codebase has been refactored into a modular structure:

### Directory Structure

```
.
├── config/
│   └── config.py          # Centralized configuration
├── src/
│   ├── main.py            # Main application class
│   ├── predictors.py      # Prediction logic (FruitPredictor class)
│   └── display.py         # Display utilities
├── models/                # All YOLO model files
├── data/                  # Video files and test data
├── tests/                 # Test scripts
├── run.py                 # Main entry point
└── requirements.txt       # Dependencies (DO NOT MODIFY VERSIONS)
```

### Key Components

#### 1. Configuration (`config/config.py`)
- **Purpose**: Centralized configuration for all settings
- **Key Settings**:
  - Model file paths (all in `models/` directory)
  - Camera index
  - Confidence threshold
  - Scan duration
  - Display settings
- **To Change Model Paths**: Edit `MODEL_PATHS` dictionary in this file

#### 2. Predictors (`src/predictors.py`)
- **FruitPredictor Class**: Handles all model predictions
  - `predict_variety()`: Detects fruit variety
  - `predict_ripeness()`: Determines ripeness based on variety
  - `predict_quality()`: Evaluates fruit quality
- **Model Loading**: All models loaded once during initialization

#### 3. Display (`src/display.py`)
- **prepare_display_frames()**: Creates the dual-pane display
- Handles text overlays and frame composition

#### 4. Main Application (`src/main.py`)
- **FruitClassificationApp Class**: Main application logic
  - Manages camera capture
  - Coordinates predictions
  - Handles user input
  - Manages scan state

### Running the Application

**Option 1**: Use the entry point script (recommended)
```bash
python run.py
```

**Option 2**: Run as module
```bash
python -m src.main
```

### Model Path Configuration

All model paths are configured in `config/config.py`. The system expects:
- Models to be in the `models/` directory
- Paths are automatically constructed relative to project root

To change model files:
1. Place new model file in `models/` directory
2. Update the corresponding path in `config/config.py`

### Benefits of This Structure

1. **Modularity**: Each component has a single responsibility
2. **Maintainability**: Easy to locate and modify code
3. **Configurability**: All settings in one place
4. **Testability**: Components can be tested independently
5. **Scalability**: Easy to add new features or models

### Migration Notes

- Old `model.py` is preserved for reference but not used
- All model files moved to `models/` directory
- All video files moved to `data/` directory
- Test scripts moved to `tests/` directory

