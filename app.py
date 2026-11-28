#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IVF Pregnancy Prediction Web Application

This Flask web application provides a user-friendly interface for predicting
IVF pregnancy outcomes using trained machine learning models. The application
supports both single patient predictions and batch processing via CSV uploads.

Key Features:
- Single patient prediction via web form
- Batch prediction via CSV file upload
- RESTful API endpoints for programmatic access
- Model information display
- CSV template download
- Real-time validation and error handling

Author: IVF Prediction System
Version: 1.0
"""

# Standard library imports
import os
import json
import pickle
import io
from datetime import datetime
import warnings

# Third-party imports
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for, send_file
import pandas as pd
import numpy as np
from werkzeug.utils import secure_filename

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Initialize Flask application
app = Flask(__name__)
app.secret_key = 'ivf_pregnancy_prediction_app_2024'  # Secret key for session management

# Add custom Jinja2 filter for number formatting
@app.template_filter('format_number')
def format_number_filter(value):
    """Format number with comma as thousands separator"""
    try:
        return "{:,}".format(int(value))
    except (ValueError, TypeError):
        return value

# File upload configuration
UPLOAD_FOLDER = 'uploads'  # Directory for uploaded files
ALLOWED_EXTENSIONS = {'csv'}  # Only CSV files are allowed for batch processing
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB maximum file size limit

# Ensure upload directory exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


def json_safe(value):
    """Convert numpy and NaN values into something Flask can serialize."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value

def allowed_file(filename):
    """
    Validate file extension for uploads.
    
    Args:
        filename (str): Name of the uploaded file
        
    Returns:
        bool: True if file extension is allowed, False otherwise
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class PregnancyPredictor:
    """
    Main class for IVF pregnancy prediction using trained machine learning models.
    
    This class handles model loading, data preprocessing, feature engineering,
    and prediction for both single patients and batch processing.
    
    Attributes:
        model_data (dict): Contains trained model, preprocessors, and metadata
        model_loaded (bool): Flag indicating if model is successfully loaded
        current_model_path (str): Path to currently loaded model
        available_models (dict): Dictionary of available models with metadata
    """
    
    def __init__(self):
        """Initialize predictor and attempt to load trained model."""
        self.model_data = None
        self.model_loaded = False
        self.current_model_path = None
        self.available_models = self._get_available_models()
        self.load_model()
    
    def _get_available_models(self):
        """
        Get list of available model files with their metadata.
        
        Returns:
            dict: Dictionary with model info
        """
        models = {
            'updated': {
                'path': 'models/pregnancy_model_updated.pkl',
                'name': 'Updated Model (2025)',
                'description': 'Latest model trained on updated dataset with 32 features',
                'version': 'v2.0',
                'data_profile': {
                    'source_file': 'combined_data_upd.csv',
                    'records': 4437,
                    'failed': 2632,
                    'successful': 1805,
                    'features': 32,
                    'split_key': 'random_75_25',
                    'protocol_key': 'before_split'
                }
            },
            'v3': {
                'path': 'models/pregnancy_model_v3.pkl',
                'name': 'Holdout Model (v3)',
                'description': 'Same updated dataset, evaluated on a locked 20% holdout. Imputer, scaler and balancing are fit on training rows only.',
                'version': 'v3.0',
                'data_profile': {
                    'source_file': 'combined_data_upd.csv',
                    'records': 4437,
                    'failed': 2632,
                    'successful': 1805,
                    'features': 32,
                    'split_key': 'holdout_80_20',
                    'protocol_key': 'train_only'
                }
            },
            'improved': {
                'path': 'models/improved_pregnancy_model.pkl',
                'name': 'Improved Model',
                'description': 'Enhanced model with advanced feature engineering',
                'version': 'v1.5',
                'data_profile': {
                    'source_file': 'combined_data.csv',
                    'records': 4438,
                    'failed': None,
                    'successful': None,
                    'features': 16,
                    'split_key': 'legacy',
                    'protocol_key': 'legacy_balanced'
                }
            },
            'original': {
                'path': 'models/pregnancy_svm_model.pkl',
                'name': 'Original SVM Model',
                'description': 'Original SVM-based model',
                'version': 'v1.0',
                'data_profile': {
                    'source_file': 'combined_data.csv',
                    'records': 4438,
                    'failed': None,
                    'successful': None,
                    'features': None,
                    'split_key': 'legacy',
                    'protocol_key': 'svm'
                }
            }
        }
        
        # Check which models actually exist
        available = {}
        for key, info in models.items():
            if os.path.exists(info['path']):
                available[key] = info
        
        return available
    
    def load_model(self, model_key=None):
        """
        Load trained machine learning model from pickle file.
        
        Args:
            model_key (str): Key of model to load ('updated', 'v3', 'improved', 'original')
                           If None, loads first available model
        
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        if model_key and model_key in self.available_models:
            model_file = self.available_models[model_key]['path']
        else:
            # Priority order: newest updated model first
            priority_order = ['v3', 'updated', 'improved', 'original']
            model_file = None
            for key in priority_order:
                if key in self.available_models:
                    model_file = self.available_models[key]['path']
                    model_key = key
                    break
            
            if not model_file:
                print(f"ERROR: No model files found!")
                return False
        
        try:
            print(f"Loading model: {model_file}")
            
            # Load pickled model data
            with open(model_file, 'rb') as f:
                self.model_data = pickle.load(f)
            
            self.model_loaded = True
            self.current_model_path = model_file
            self.current_model_key = model_key
            
            print(f"Model loaded successfully: {self.available_models[model_key]['name']}")
            return True
        except Exception as e:
            print(f"ERROR loading model: {e}")
            return False
    
    def get_current_model_info(self):
        """
        Get information about currently loaded model.
        
        Returns:
            dict: Model information including metadata and performance metrics
        """
        if not self.model_loaded:
            return None
        
        info = {
            'path': self.current_model_path,
            'key': self.current_model_key,
            **self.available_models[self.current_model_key]
        }
        
        # Add performance metrics from model_data
        if 'model_info' in self.model_data:
            info['metrics'] = self.model_data['model_info']
        
        return info

    def public_state(self):
        """JSON-ready snapshot of the loaded model, its metrics and dataset."""
        if not self.model_loaded:
            return None

        catalog = self.available_models[self.current_model_key]
        metrics = {}
        if 'model_info' in self.model_data:
            metrics = json_safe(self.model_data['model_info'])

        top_features = []
        model = self.model_data.get('model')
        feature_names = self.model_data.get('feature_names') or []
        if model is not None and hasattr(model, 'feature_importances_') and len(feature_names):
            importances = np.asarray(model.feature_importances_, dtype=float)
            limit = min(8, len(feature_names), len(importances))
            order = np.argsort(importances)[::-1][:limit]
            top_features = [
                {'name': feature_names[index], 'importance': float(importances[index])}
                for index in order
            ]

        return {
            'key': self.current_model_key,
            'name': catalog['name'],
            'description': catalog['description'],
            'version': catalog['version'],
            'data_profile': catalog.get('data_profile'),
            'metrics': metrics,
            'top_features': top_features
        }
    
    def prepare_input_data(self, patient_data):
        """
        Prepare and engineer features from raw patient data for model prediction.
        
        This method performs several critical preprocessing steps:
        1. Converts comma decimal separators to dots (European format support)
        2. Creates engineered features that improve model performance
        3. Ensures feature consistency with training data
        
        Args:
            patient_data (dict): Raw patient data from form or CSV
            
        Returns:
            pandas.DataFrame: Preprocessed data ready for model prediction
        """
        # Convert single patient record to DataFrame
        df = pd.DataFrame([patient_data])
        
        # Handle European decimal format (comma as decimal separator)
        for col in df.columns:
            if df[col].dtype == 'object':
                # Convert comma decimal separators to dots for pandas compatibility
                df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Feature Engineering (must match training pipeline exactly)
        
        # Age-related features - important predictors for IVF success
        if "Wife's age" in df.columns and "Husband's age" in df.columns:
            df['Age_Difference'] = df["Husband's age"] - df["Wife's age"]
            df['Average_Age'] = (df["Wife's age"] + df["Husband's age"]) / 2
            df['Wife_Age_Risk'] = (df["Wife's age"] >= 35).astype(int)  # Advanced maternal age risk
        
        excellent_col = "Mature blastocyst  Excellent and good (AA, AB, BA, BB)"
        poor_col = "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)"
        
        if "Wife's age" in df.columns:
            df['Wife_Age_Risk_35'] = (df["Wife's age"] >= 35).astype(int)
            df['Wife_Age_Risk_40'] = (df["Wife's age"] >= 40).astype(int)
            df['Wife_Optimal_Age'] = ((df["Wife's age"] >= 25) & (df["Wife's age"] <= 35)).astype(int)
        
        if "Husband's age" in df.columns and "Wife's age" in df.columns:
            df['Both_Optimal_Age'] = (
                (df["Wife's age"] >= 25) & (df["Wife's age"] <= 35) &
                (df["Husband's age"] >= 25) & (df["Husband's age"] <= 45)
            ).astype(int)
        
        # Blastocyst quality features - critical for embryo viability
        if excellent_col in df.columns and poor_col in df.columns:
            df['Total_Blastocysts'] = df[excellent_col].fillna(0) + df[poor_col].fillna(0)
            df['Quality_Ratio'] = df[excellent_col].fillna(0) / (df['Total_Blastocysts'] + 1)  # Avoid division by zero
            df['Has_Excellent'] = (df[excellent_col] > 0).astype(int)
            df['Multiple_Excellent'] = (df[excellent_col] >= 2).astype(int)
            df['Only_Poor'] = ((df[excellent_col].fillna(0) == 0) & (df[poor_col].fillna(0) > 0)).astype(int)
        
        # Anti-Müllerian Hormone (AMH) features - ovarian reserve indicator
        if 'amh' in df.columns:
            df['AMH_Low'] = (df['amh'] < 1.0).astype(int)  # Low ovarian reserve flag
            df['AMH_Very_Low'] = (df['amh'] < 0.5).astype(int)
            df['AMH_Optimal'] = ((df['amh'] >= 1.0) & (df['amh'] <= 4.0)).astype(int)
            df['AMH_Available'] = (~df['amh'].isna()).astype(int)  # Data availability flag
        
        if 'BMI' in df.columns:
            df['BMI_Underweight'] = (df['BMI'] < 18.5).astype(int)
            df['BMI_Normal'] = ((df['BMI'] >= 18.5) & (df['BMI'] < 25)).astype(int)
            df['BMI_Overweight'] = ((df['BMI'] >= 25) & (df['BMI'] < 30)).astype(int)
            df['BMI_Obese'] = (df['BMI'] >= 30).astype(int)
        
        if 'Endometrial thickness on day of hCG' in df.columns:
            df['Endo_Optimal'] = (df['Endometrial thickness on day of hCG'] >= 8).astype(int)
            df['Endo_Thin'] = (df['Endometrial thickness on day of hCG'] < 7).astype(int)
        
        if 'Number of follicles (ultrasound protocol)' in df.columns:
            follicles = df['Number of follicles (ultrasound protocol)']
            df['Follicles_Good'] = (follicles >= 10).astype(int)
            df['Follicles_Poor'] = (follicles < 5).astype(int)
            df['Follicles_Optimal'] = ((follicles >= 10) & (follicles <= 20)).astype(int)
        
        # Ensure feature consistency with training data
        feature_names = self.model_data['feature_names']
        
        # Add missing features with default values
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0  # Default value for missing features
        
        # Reorder columns to match training data exactly
        df = df[feature_names]
        
        return df
    
    def predict_single_patient(self, patient_data):
        """
        Generate prediction for a single patient's IVF outcome.
        
        Applies the complete machine learning pipeline:
        1. Feature engineering and data preparation
        2. Missing value imputation using training statistics
        3. Feature scaling using training parameters
        4. Model prediction with probability estimates
        
        Args:
            patient_data (dict): Patient's medical parameters
            
        Returns:
            dict: Prediction results with probabilities and metadata, or None if error
        """
        if not self.model_loaded:
            return None
        
        try:
            # Step 1: Prepare data with feature engineering
            df = self.prepare_input_data(patient_data)
            
            # Step 2: Apply preprocessing pipeline (must match training exactly)
            X_filled = self.model_data['imputer'].transform(df)  # Fill missing values
            X_scaled = self.model_data['scaler'].transform(X_filled)  # Scale features
            
            # Step 3: Generate prediction and probability estimates
            prediction = self.model_data['model'].predict(X_scaled)[0]  # Binary prediction (0/1)
            probabilities = self.model_data['model'].predict_proba(X_scaled)[0]  # [failure_prob, success_prob]
            
            # Step 4: Format results for web interface
            result = {
                'prediction': int(prediction),
                'prediction_text': 'Success' if prediction == 1 else 'Failure',
                'failure_probability': round(probabilities[0], 3),
                'success_probability': round(probabilities[1], 3),
                'confidence': round(max(probabilities), 3),  # Highest probability as confidence
                'model_info': self.model_data['model_info']
            }
            
            return result
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None
    
    def predict_batch(self, df):
        """
        Process batch predictions for multiple patients from CSV data.
        
        Iterates through each row of the DataFrame and applies the single patient
        prediction pipeline. Handles errors gracefully by continuing processing
        and marking failed predictions.
        
        Args:
            df (pandas.DataFrame): DataFrame containing patient data
            
        Returns:
            list: List of prediction results for each patient, or None if error
        """
        if not self.model_loaded:
            return None
        
        try:
            results = []
            
            # Process each patient record
            for index, row in df.iterrows():
                # Convert DataFrame row to dictionary format
                patient_data = row.to_dict()
                
                # Apply single patient prediction pipeline
                result = self.predict_single_patient(patient_data)
                
                if result:
                    # Successful prediction - add metadata
                    result['row_index'] = index + 1  # Human-readable row number
                    result['patient_data'] = patient_data  # Original input for review
                    results.append(result)
                else:
                    # Failed prediction - create error record
                    results.append({
                        'row_index': index + 1,
                        'prediction': None,
                        'prediction_text': 'Error',
                        'failure_probability': None,
                        'success_probability': None,
                        'confidence': None,
                        'patient_data': patient_data,
                        'error': 'Prediction failed'
                    })
            
            return results
            
        except Exception as e:
            print(f"Error in batch prediction: {e}")
            return None
    
    def validate_csv_columns(self, df):
        """
        Validate that uploaded CSV file contains required medical data columns.
        
        Checks for essential columns needed for prediction and ensures the file
        contains meaningful medical data rather than arbitrary data.
        
        Args:
            df (pandas.DataFrame): Uploaded CSV data
            
        Returns:
            tuple: (is_valid: bool, message: str) - validation result and description
        """
        # Essential columns that must be present for any prediction
        required_columns = ["Wife's age", "Husband's age"]
        
        # Additional medical parameters that enhance prediction accuracy
        optional_columns = [
            'amh',  # Anti-Müllerian Hormone - ovarian reserve
            'Endometrial thickness on day of hCG',  # Endometrial receptivity
            'Number of follicles (ultrasound protocol)',  # Ovarian response
            'Mature blastocyst  Excellent and good (AA, AB, BA, BB)',  # Embryo quality
            'Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)',  # Poor quality embryos
            'BMI'  # Body Mass Index - affects IVF success
        ]
        
        # Validate required columns are present
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            return False, f"Missing required columns: {', '.join(missing_required)}"
        
        # Ensure file contains meaningful medical data
        valid_columns = required_columns + optional_columns
        present_columns = [col for col in valid_columns if col in df.columns]
        
        if len(present_columns) < 2:
            return False, "CSV file doesn't contain expected medical data columns"
        
        return True, "Valid CSV format"

# Initialize global predictor instance
# This loads the trained model once at application startup
predictor = PregnancyPredictor()

# ================================
# FLASK ROUTE HANDLERS
# ================================

@app.route('/')
def index():
    """
    Render the main page with patient data input form.
    
    This is the primary user interface where medical professionals
    can enter individual patient parameters for IVF outcome prediction.
    
    Returns:
        str: Rendered HTML template for the main page
    """
    model_info = None
    current_model_info = None
    
    if predictor.model_loaded:
        model_info = predictor.model_data['model_info']
        current_model_info = predictor.get_current_model_info()
    
    return render_template('index.html', 
                         model_info=model_info,
                         current_model_info=current_model_info)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Process single patient prediction from web form submission.
    
    Extracts patient data from the HTML form, validates inputs,
    generates prediction using the ML model, and returns results.
    Handles various error conditions gracefully with user feedback.
    
    Returns:
        str: Rendered result page or redirect to main page on error
    """
    try:
        # Extract and structure patient data from form
        # Convert form fields to appropriate data types
        patient_data = {
            "Wife's age": float(request.form.get('wife_age', 0)),
            "Husband's age": float(request.form.get('husband_age', 0)),
            # Optional fields - use NaN if not provided
            "amh": float(request.form.get('amh')) if request.form.get('amh') else np.nan,
            "Endometrial thickness on day of hCG": float(request.form.get('endometrial_thickness')) if request.form.get('endometrial_thickness') else np.nan,
            "Number of follicles (ultrasound protocol)": float(request.form.get('follicles')) if request.form.get('follicles') else np.nan,
            "Mature blastocyst  Excellent and good (AA, AB, BA, BB)": float(request.form.get('excellent_blastocysts')) if request.form.get('excellent_blastocysts') else np.nan,
            "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)": float(request.form.get('poor_blastocysts')) if request.form.get('poor_blastocysts') else np.nan,
            "BMI": float(request.form.get('bmi')) if request.form.get('bmi') else np.nan
        }
        
        # Generate prediction using trained model
        result = predictor.predict_single_patient(patient_data)
        
        # Handle prediction failure
        if result is None:
            flash('Prediction error. Please check that the model is loaded correctly.', 'error')
            return redirect(url_for('index'))
        
        # Augment result with additional information for display
        result['patient_data'] = patient_data  # Include original input for verification
        result['timestamp'] = datetime.now().strftime('%d.%m.%Y %H:%M:%S')  # When prediction was made
        
        return render_template('result.html', result=result)
        
    except ValueError as e:
        # Handle invalid numeric input
        flash('Data error: invalid numeric values. Please check entered data.', 'error')
        return redirect(url_for('index'))
    except Exception as e:
        # Handle any other unexpected errors
        flash(f'An error occurred: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    RESTful API endpoint for programmatic access to prediction functionality.
    
    Accepts JSON data with patient parameters and returns prediction results
    in JSON format. Useful for integration with other systems or automated
    workflows.
    
    Expected JSON format:
    {
        "Wife's age": 32,
        "Husband's age": 35,
        "amh": 2.5,
        ... other optional parameters
    }
    
    Returns:
        JSON: Prediction results or error message with appropriate HTTP status
    """
    try:
        # Parse JSON data from request body
        data = request.get_json()
        
        # Validate that data was provided
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Generate prediction using the same pipeline as web interface
        result = predictor.predict_single_patient(data)
        
        # Handle prediction failure
        if result is None:
            return jsonify({'error': 'Model prediction failed'}), 500
        
        # Return successful prediction in JSON format
        result.pop('model_info', None)
        return jsonify({
            'status': 'success',
            'prediction': json_safe(result)
        })
        
    except Exception as e:
        # Return error details for debugging
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """Model details now live in the main workspace and settings."""
    return redirect(url_for('index'))


@app.route('/health')
def health():
    """
    Health check endpoint for monitoring application status.
    
    Useful for load balancers, monitoring systems, and deployment
    health checks to ensure the application and model are functioning.
    
    Returns:
        JSON: Application health status and model availability
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.model_loaded,
        'timestamp': datetime.now().isoformat()
    })

def batch_error(code):
    """Send a batch failure either as JSON or as a flash back to the form."""
    if 'application/json' in request.headers.get('Accept', ''):
        return jsonify({'success': False, 'error': code}), 400
    messages = {
        'no_file': 'No file selected',
        'bad_type': 'Only CSV files are allowed',
        'unreadable': 'Unable to read CSV file. Please check file encoding.',
        'invalid_csv': 'Invalid CSV format. Age columns are required.',
        'empty': 'CSV file is empty',
        'too_many': 'Too many rows. Maximum 1000 rows allowed.',
        'predict_error': 'Error processing predictions'
    }
    flash(messages.get(code, code), 'error')
    return redirect(url_for('index'))


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    """
    Handle CSV file upload and process batch predictions for multiple patients.
    
    This endpoint manages the complete batch processing workflow:
    1. File validation and security checks
    2. Multi-encoding CSV parsing with European format support
    3. Data structure validation
    4. Batch prediction processing
    5. Statistical analysis of results
    
    Returns:
        str: Rendered batch results page or redirect on error
    """
    try:
        # Step 1: Validate file upload
        if 'csv_file' not in request.files:
            return batch_error('no_file')
        
        file = request.files['csv_file']
        
        # Ensure a file was actually selected
        if file.filename == '':
            return batch_error('no_file')
        
        # Security check: only allow CSV files
        if not allowed_file(file.filename):
            return batch_error('bad_type')
        
        # Step 2: Parse CSV with robust encoding handling
        try:
            # Support multiple encodings common in medical data
            encodings = ['utf-8', 'cp1251', 'iso-8859-1']  # UTF-8, Cyrillic, Latin-1
            df = None
            
            # Try each encoding until one works
            for encoding in encodings:
                try:
                    file.seek(0)  # Reset file pointer for retry
                    # European CSV format: semicolon separator, comma decimal
                    df = pd.read_csv(file, encoding=encoding, sep=';', decimal=',')
                    break
                except UnicodeDecodeError:
                    continue  # Try next encoding
            
            if df is None:
                return batch_error('unreadable')
                
        except Exception:
            return batch_error('unreadable')
        
        # Step 3: Validate data structure
        is_valid, message = predictor.validate_csv_columns(df)
        if not is_valid:
            return batch_error('invalid_csv')
        
        # Check data size constraints
        if len(df) == 0:
            return batch_error('empty')
        
        if len(df) > 1000:  # Prevent memory/performance issues
            return batch_error('too_many')
        
        # Clean up column names (remove leading/trailing spaces)
        df.columns = df.columns.str.strip()
        
        # Step 4: Process batch predictions
        results = predictor.predict_batch(df)
        
        if results is None:
            return batch_error('predict_error')
        
        # Step 5: Calculate summary statistics for results overview
        successful_predictions = [r for r in results if r['prediction'] == 1]
        failed_predictions = [r for r in results if r['prediction'] == 0]
        error_predictions = [r for r in results if r['prediction'] is None]
        
        statistics = {
            'total_cases': len(results),
            'successful_predictions': len(successful_predictions),
            'failed_predictions': len(failed_predictions),
            'error_predictions': len(error_predictions),
            'success_rate': round(len(successful_predictions) / len(results) * 100, 1) if results else 0
        }
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%d.%m.%Y %H:%M:%S')

        if 'application/json' in request.headers.get('Accept', ''):
            slim_results = []
            for row in results:
                slim_results.append(json_safe({
                    'row_index': row.get('row_index'),
                    'prediction': row.get('prediction'),
                    'prediction_text': row.get('prediction_text'),
                    'failure_probability': row.get('failure_probability'),
                    'success_probability': row.get('success_probability'),
                    'confidence': row.get('confidence'),
                    'error': row.get('error'),
                    'wife_age': (row.get('patient_data') or {}).get("Wife's age"),
                    'husband_age': (row.get('patient_data') or {}).get("Husband's age")
                }))
            return jsonify({
                'success': True,
                'results': slim_results,
                'statistics': statistics,
                'filename': filename,
                'timestamp': timestamp
            })

        # Render results page with all data
        return render_template('batch_results.html', 
                             results=results, 
                             statistics=statistics,
                             filename=filename,
                             timestamp=timestamp)
        
    except Exception:
        return batch_error('predict_error')

@app.route('/download_template')
def download_template():
    """
    Generate and download a CSV template file for batch uploads.
    
    Creates a properly formatted CSV template with:
    - Correct column headers matching model expectations
    - Example data showing proper formatting
    - European decimal format (comma as decimal separator)
    - Semicolon as field separator
    
    Returns:
        File: CSV template file download or redirect on error
    """
    try:
        # Define all supported medical parameters in correct order
        template_columns = [
            "Wife's age",  # Required: Female patient age
            "Husband's age",  # Required: Male partner age
            "amh",  # Anti-Müllerian Hormone level
            "Endometrial thickness on day of hCG",  # Endometrial receptivity measure
            "Number of follicles (ultrasound protocol)",  # Ovarian response
            "Mature blastocyst  Excellent and good (AA, AB, BA, BB)",  # High-quality embryos
            "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)",  # Poor-quality embryos
            "BMI"  # Body Mass Index
        ]
        
        # Create example data with realistic medical values
        # Using European decimal format (comma) for international compatibility
        example_data = {
            "Wife's age": ["32"],  # Typical reproductive age
            "Husband's age": ["35"],  # Partner age
            "amh": ["2,5"],  # Normal AMH level (ng/mL)
            "Endometrial thickness on day of hCG": ["10,5"],  # Good thickness (mm)
            "Number of follicles (ultrasound protocol)": ["8"],  # Adequate response
            "Mature blastocyst  Excellent and good (AA, AB, BA, BB)": ["3"],  # Quality embryos
            "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)": ["1"],  # Poor quality
            "BMI": ["23,8"]  # Normal BMI range
        }
        
        # Create DataFrame with template structure
        df_template = pd.DataFrame(example_data)
        
        # Generate CSV in memory (avoids temporary files)
        output = io.StringIO()
        df_template.to_csv(output, index=False, sep=';')  # European CSV format
        output.seek(0)
        
        # Convert to bytes for file download
        mem = io.BytesIO()
        mem.write(output.getvalue().encode('utf-8'))
        mem.seek(0)
        
        # Send file with appropriate headers
        return send_file(
            mem,
            mimetype='text/csv',
            as_attachment=True,
            download_name='template_ivf_data.csv'
        )
        
    except Exception as e:
        flash(f'Error creating template: {str(e)}', 'error')
        return redirect(url_for('index'))

# ================================
# MODEL MANAGEMENT ROUTES
# ================================

@app.route('/api/models/list')
def list_models():
    """
    Get list of available models.
    
    Returns:
        JSON: List of available models with metadata
    """
    models = []
    for key, info in predictor.available_models.items():
        model_info = {
            'key': key,
            'name': info['name'],
            'description': info['description'],
            'version': info['version'],
            'data_profile': info.get('data_profile'),
            'is_current': key == predictor.current_model_key if predictor.model_loaded else False
        }
        models.append(model_info)
    
    return jsonify({
        'success': True,
        'models': models,
        'current_model': predictor.current_model_key if predictor.model_loaded else None
    })

@app.route('/api/models/switch', methods=['POST'])
def switch_model():
    """
    Switch to a different model.
    
    Expects JSON with 'model_key' field.
    
    Returns:
        JSON: Success status and model information
    """
    try:
        data = request.get_json()
        model_key = data.get('model_key')
        
        if not model_key:
            return jsonify({
                'success': False,
                'error': 'No model_key provided'
            }), 400
        
        if model_key not in predictor.available_models:
            return jsonify({
                'success': False,
                'error': f'Model {model_key} not found'
            }), 404
        
        # Load the requested model
        success = predictor.load_model(model_key)
        
        if success:
            model_info = predictor.public_state()
            return jsonify({
                'success': True,
                'message': f'Switched to {model_info["name"]}',
                'model_info': model_info
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to load model'
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/models/current')
def get_current_model():
    """
    Get information about currently loaded model.
    
    Returns:
        JSON: Current model information and metrics
    """
    if not predictor.model_loaded:
        return jsonify({
            'success': False,
            'error': 'No model loaded'
        }), 500
    
    return jsonify({
        'success': True,
        'model_info': predictor.public_state()
    })

# ================================
# APPLICATION ENTRY POINT
# ================================

if __name__ == '__main__':
    # Display startup information and model status
    print("Starting IVF pregnancy prediction web application")
    print("="*60)
    
    # Show model loading status and performance metrics
    if predictor.model_loaded:
        print("Model loaded successfully")
        info = predictor.model_data['model_info']
        print(f"Model: {info.get('name', 'Unknown')}")
        print(f"F1-Score: {info.get('f1_score', 'Unknown'):.3f}")
        print(f"ROC-AUC: {info.get('roc_auc', 'Unknown'):.3f}")
        print(f"Features: {info.get('features_used', 'Unknown')}")
        if 'improvement_over_baseline' in info:
            print(f"Improvement: +{info['improvement_over_baseline']:.3f} over baseline")
    else:
        print("Model not loaded! Run quick_model_improvement.py")
    
    # Display access information
    print("\nWeb interface available at: http://localhost:5000")
    print("API available at: http://localhost:5000/api/predict")
    
    # Start Flask development server
    # Note: In production, use a proper WSGI server like gunicorn
    app.run(debug=True, host='0.0.0.0', port=5000)

