"""
Main entry point for the Fruit Classification System
Run this file from the project root to start the application
"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from src.main import FruitClassificationApp

if __name__ == "__main__":
    app = FruitClassificationApp()
    app.run()

