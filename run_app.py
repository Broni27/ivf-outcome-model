#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IVF Pregnancy Prediction Web Application Launcher

This script provides a robust launcher for the IVF pregnancy prediction
web application with comprehensive pre-flight checks and error handling.

Features:
- Dependency validation
- Model availability verification
- Graceful error handling and user guidance
- Proper application startup with configuration
- Clean shutdown handling

Usage:
    python run_app.py

Requirements:
- All dependencies from requirements.txt installed
- Trained model file (pregnancy_svm_model.pkl) available
- Port 5000 available for web server

Author: IVF Prediction System
Version: 1.0
"""

# Standard library imports
import os
import sys

# Import main Flask application
from app import app

def check_model_exists():
    """
    Verify that the trained machine learning model file exists.
    
    The application requires a trained model file to function. This function
    checks for the model file and provides clear instructions if missing.
    
    Returns:
        bool: True if model file exists, False otherwise
    """
    model_file = 'pregnancy_svm_model.pkl'
    
    # Check if model file exists in current directory
    if not os.path.exists(model_file):
        print("ERROR: Model file not found!")
        print(f"📁 Expected path: {os.path.abspath(model_file)}")
        print("\nTo solve the problem:")
        print("1. Run model training: python train_final_svm_model.py")
        print("2. Make sure pregnancy_svm_model.pkl file is created")
        print("3. Restart the web application")
        return False
    
    print(f"Model found: {model_file}")
    return True

def check_dependencies():
    """
    Validate that all required Python packages are installed.
    
    Attempts to import critical dependencies and provides installation
    guidance if any are missing.
    
    Returns:
        bool: True if all dependencies are available, False otherwise
    """
    try:
        # Test critical imports for the application
        import flask  # Web framework
        import pandas  # Data manipulation
        import numpy  # Numerical computing
        import sklearn  # Machine learning
        
        print("All dependencies installed")
        return True
    except ImportError as e:
        print(f"ERROR: Missing dependency - {e}")
        print("\nTo install dependencies:")
        print("pip install -r requirements.txt")
        return False

def main():
    """
    Main application launcher with comprehensive startup checks.
    
    Performs all necessary validation steps before starting the web server:
    1. Dependency verification
    2. Model availability check
    3. Server startup with proper configuration
    4. Graceful error handling and shutdown
    """
    print("STARTING IVF PREGNANCY PREDICTION WEB APPLICATION")
    print("=" * 65)
    
    # Step 1: Validate Python dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Step 2: Verify trained model availability
    if not check_model_exists():
        sys.exit(1)
    
    # Step 3: Display server information
    print("\nStarting server...")
    print("Address: http://localhost:5000")
    print("To stop: Ctrl+C")
    print("-" * 40)
    
    # Step 4: Start Flask development server
    try:
        app.run(
            debug=True,  # Enable debug mode for development
            host='0.0.0.0',  # Accept connections from all interfaces
            port=5000,  # Standard port for the application
            use_reloader=True  # Auto-restart on code changes
        )
    except KeyboardInterrupt:
        # Handle clean shutdown on Ctrl+C
        print("\n\nServer stopped by user")
    except Exception as e:
        # Handle any startup errors
        print(f"\nError starting server: {e}")
        sys.exit(1)

# ================================
# APPLICATION LAUNCHER ENTRY POINT
# ================================

if __name__ == "__main__":
    # Execute main launcher function when script is run directly
    main()