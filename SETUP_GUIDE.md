# Setup Guide

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify model files are in place**:
   - Check that all model files are in the `models/` directory
   - Default expected files:
     - `variety1.pt`
     - `best redladyripeness.pt`
     - `best solo ripeness1.pt`
     - `best quality1.pt`

3. **Configure settings** (if needed):
   - Edit `config/config.py` to change:
     - Camera index (default: 1, try 0 if camera doesn't work)
     - Model file paths (if your files have different names)
     - Confidence threshold
     - Scan duration

4. **Run the application**:
   ```bash
   python run.py
   ```

## What Changed

### Repository Organization
- ✅ Created organized directory structure:
  - `config/` - Configuration files
  - `src/` - Source code (modular components)
  - `models/` - All model files (.pt)
  - `data/` - Video files and test data
  - `tests/` - Test scripts
  - `scripts/` - Old scripts (for reference)

### Code Refactoring
- ✅ Split monolithic `model.py` into modular components:
  - `src/predictors.py` - Prediction logic
  - `src/display.py` - Display functions
  - `src/main.py` - Main application
- ✅ Created centralized configuration (`config/config.py`)
- ✅ All model paths are now configurable in one place

### Files Created
- `run.py` - Main entry point
- `README.md` - Documentation
- `.gitignore` - Git ignore rules
- `ARCHITECTURE.md` - Architecture overview
- `SETUP_GUIDE.md` - This file

### Files Moved
- All `.pt` files → `models/` directory
- All `.mp4` files → `data/` directory
- Old scripts → `scripts/` directory

## Important Notes

1. **Library Versions**: Do NOT modify `requirements.txt` - versions are locked for compatibility

2. **Model Paths**: If you need to change model files:
   - Place new file in `models/` directory
   - Update path in `config/config.py` (MODEL_PATHS dictionary)

3. **Camera Settings**: If camera doesn't open:
   - Change `CAMERA_INDEX` in `config/config.py` (try 0 or 1)

4. **Running Tests**: 
   ```bash
   python tests/test_variety.py
   ```

## Troubleshooting

### Import Errors
- Make sure you're running from the project root directory
- Verify virtual environment is activated
- Check that all dependencies are installed

### Model Not Found
- Verify model files exist in `models/` directory
- Check file names match exactly in `config/config.py`
- File names are case-sensitive

### Camera Issues
- Try changing `CAMERA_INDEX` in `config/config.py`
- Ensure no other application is using the camera
- Check camera permissions

## Ready for GitHub

Your repository is now organized and ready to upload to GitHub:
- ✅ Clean directory structure
- ✅ Modular, maintainable code
- ✅ Comprehensive documentation
- ✅ Proper .gitignore file
- ✅ All dependencies listed

