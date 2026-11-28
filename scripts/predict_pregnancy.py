#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IVF Pregnancy Prediction Script

Command-line tool for applying trained machine learning models to new patient data.
This script processes CSV files containing patient information and generates
predictions for IVF pregnancy outcomes.

Features:
- Batch processing of patient data from CSV files
- Robust data preprocessing with European format support
- Feature engineering pipeline matching training data
- Comprehensive prediction results with confidence scores
- Detailed statistics and top case analysis

Usage:
    python predict_pregnancy.py <input_file.csv> [output_file.csv]

Input CSV Requirements:
- Semicolon (;) field separator
- Comma (,) decimal separator
- Same column structure as training data
- Optional PMC column for patient identification

Author: IVF Prediction System
Version: 1.0
"""

# Standard library imports
import sys
import os
import pickle
from datetime import datetime
import warnings

# Third-party scientific computing libraries
import pandas as pd
import numpy as np

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def load_model():
    """
    Load trained machine learning model and associated preprocessing components.
    
    Attempts to load the pickled model file containing:
    - Trained SVM/ML model
    - Data imputer for missing values
    - Feature scaler for normalization
    - Feature names list
    - Model performance metadata
    
    Returns:
        dict: Model data package or None if loading fails
    """
    model_file = 'pregnancy_svm_model.pkl'
    
    # Check if model file exists
    if not os.path.exists(model_file):
        print(f"ERROR: Model file {model_file} not found!")
        print("First run: python3 train_final_svm_model.py")
        return None
    
    try:
        # Load pickled model data
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        # Display model information for verification
        print(f"Model loaded from file: {model_file}")
        print(f"Model information:")
        info = model_data['model_info']
        print(f"   Test accuracy: {info['accuracy']:.3f}")
        print(f"   Recall: {info['recall']:.3f}")
        print(f"   Test set size: {info['test_size']}")
        
        return model_data
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None

def prepare_prediction_data(df, feature_names):
    """
    Prepare input data for prediction by applying preprocessing pipeline.
    
    This function performs essential data preparation steps:
    1. Handles European decimal format (comma to dot conversion)
    2. Preserves patient identification (PMC) if present
    3. Ensures feature consistency with training data
    4. Reports data quality issues
    
    Args:
        df (pandas.DataFrame): Raw input data from CSV
        feature_names (list): Expected feature names from training
        
    Returns:
        tuple: (processed_dataframe, pmc_values) ready for model prediction
    """
    print(f"Preparing data for prediction...")
    
    # Keep original data for PMC extraction
    original_df = df.copy()
    
    # Convert European decimal format to standard format
    # Process all columns except PMC (patient identifier)
    for col in df.columns:
        if col != 'PMC':  # Preserve PMC as-is
            # Convert comma decimal separators to dots
            df[col] = df[col].astype(str).str.replace(',', '.').replace('', np.nan)
            # Convert to numeric, coercing invalid values to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Extract and preserve PMC values for result identification
    pmc_values = None
    if 'PMC' in df.columns:
        pmc_values = original_df['PMC'].values
        df = df.drop('PMC', axis=1)  # Remove from feature set
    
    # Ensure feature consistency with training data
    expected_features = set(feature_names)
    actual_features = set(df.columns)
    
    # Handle feature mismatches
    if expected_features != actual_features:
        missing = expected_features - actual_features
        extra = actual_features - expected_features
        
        # Report discrepancies
        if missing:
            print(f"WARNING: Missing features: {missing}")
        if extra:
            print(f"WARNING: Extra features (will be removed): {extra}")
        
        # Add missing features with NaN (imputer will handle)
        for feature in missing:
            df[feature] = np.nan
        
        # Remove extra features not used in training
        df = df[feature_names]
    
    # Ensure column order matches training data exactly
    df = df[feature_names]
    
    print(f"Data prepared: {df.shape[0]} records, {df.shape[1]} features")
    
    # Report missing value statistics for data quality assessment
    missing_info = df.isnull().sum()
    if missing_info.sum() > 0:
        print(f"Missing values:")
        for col, missing in missing_info.items():
            if missing > 0:
                print(f"   {col}: {missing} ({missing/len(df)*100:.1f}%)")
    
    return df, pmc_values

def make_predictions(model_data, input_file, output_file=None):
    """
    Execute complete prediction pipeline for batch processing.
    
    This function orchestrates the entire prediction workflow:
    1. Load and validate input CSV data
    2. Apply data preprocessing pipeline
    3. Generate predictions with confidence scores
    4. Calculate comprehensive statistics
    5. Identify most promising cases
    6. Save results to output file
    
    Args:
        model_data (dict): Loaded model package with preprocessors
        input_file (str): Path to input CSV file
        output_file (str, optional): Output file path (auto-generated if None)
        
    Returns:
        pandas.DataFrame: Results DataFrame with predictions and metadata
    """
    print(f"\nPREGNANCY PREDICTION")
    print("="*50)
    
    # Step 1: Load input data
    print(f"Loading data from file: {input_file}")
    
    try:
        # Load CSV with European format (semicolon separator, comma decimal)
        df = pd.read_csv(input_file, delimiter=';', decimal=',')
        print(f"Data loaded: {df.shape[0]} records, {df.shape[1]} columns")
    except Exception as e:
        print(f"ERROR loading file: {e}")
        return
    
    # Step 2: Data preparation and feature engineering
    X, pmc_values = prepare_prediction_data(df, model_data['feature_names'])
    
    # Step 3: Apply preprocessing pipeline (must match training exactly)
    print(f"\nApplying preprocessing...")
    
    # Fill missing values using training statistics
    X_filled = model_data['imputer'].transform(X)
    print("Missing values filled with median")
    
    # Scale features using training parameters
    X_scaled = model_data['scaler'].transform(X_filled)
    print("Data scaled")
    
    # Step 4: Generate predictions
    print(f"\nMaking predictions...")
    predictions = model_data['model'].predict(X_scaled)  # Binary predictions (0/1)
    probabilities = model_data['model'].predict_proba(X_scaled)  # Probability estimates
    
    # Step 5: Format results for output
    results = []
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        result = {
            'Номер_записи': i + 1,  # Record number
            'Предсказание': 'Успех' if pred == 1 else 'Неудача',  # Text prediction
            'Предсказание_код': int(pred),  # Numeric prediction (0/1)
            'Вероятность_неудачи': round(prob[0], 3),  # Failure probability
            'Вероятность_успеха': round(prob[1], 3),  # Success probability
            'Уверенность': round(max(prob), 3)  # Confidence (max probability)
        }
        
        # Include PMC (patient ID) if available
        if pmc_values is not None:
            result['PMC'] = pmc_values[i]
        
        results.append(result)
    
    # Step 6: Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Step 7: Calculate and display statistics
    success_count = (predictions == 1).sum()
    failure_count = (predictions == 0).sum()
    avg_success_prob = probabilities[:, 1].mean()
    
    print(f"Predictions completed!")
    print(f"\nPrediction statistics:")
    print(f"   Total records: {len(predictions)}")
    print(f"   Predicted successes: {success_count} ({success_count/len(predictions)*100:.1f}%)")
    print(f"   Predicted failures: {failure_count} ({failure_count/len(predictions)*100:.1f}%)")
    print(f"   Average success probability: {avg_success_prob:.3f}")
    
    # Step 8: Highlight most promising cases for clinical attention
    top_cases = results_df.nlargest(5, 'Вероятность_успеха')
    print(f"\nTOP-5 most promising cases:")
    for _, case in top_cases.iterrows():
        pmc_str = f" (PMC: {case['PMC']})" if 'PMC' in case else ""
        print(f"   #{case['Номер_записи']}: {case['Предсказание']} - {case['Вероятность_успеха']:.3f}{pmc_str}")
    
    # Step 9: Save results to file
    if output_file is None:
        # Generate timestamped filename if not specified
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"predictions_{timestamp}.csv"
    
    # Save with European CSV format and UTF-8 BOM for Excel compatibility
    results_df.to_csv(output_file, index=False, sep=';', encoding='utf-8-sig')
    print(f"\nResults saved to file: {output_file}")
    
    return results_df

def main():
    """
    Main function for command-line interface.
    
    Handles command-line argument parsing, file validation, and orchestrates
    the complete prediction workflow. Provides comprehensive usage information
    and error handling.
    """
    # Display usage information if no arguments provided
    if len(sys.argv) < 2:
        print("IVF PREGNANCY PREDICTION PROGRAMME")
        print("="*55)
        print("\nUsage:")
        print("  python3 predict_pregnancy.py <input_file> [output_file]")
        print("\nExample:")
        print("  python3 predict_pregnancy.py new_patients.csv results.csv")
        print("\nInput file requirements:")
        print("  - CSV format with ';' delimiter")
        print("  - Same columns as in training data (except result)")
        print("  - Can include PMC column (will be saved in results)")
        return
    
    # Parse command-line arguments
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Validate input file exists
    if not os.path.exists(input_file):
        print(f"ERROR: File {input_file} not found!")
        return
    
    # Load trained model and preprocessors
    model_data = load_model()
    if model_data is None:
        return
    
    # Execute prediction pipeline
    results = make_predictions(model_data, input_file, output_file)
    
    print(f"\nDone! Predictions completed successfully.")

# ================================
# SCRIPT ENTRY POINT
# ================================

if __name__ == "__main__":
    # Execute main function when script is run directly
    main()