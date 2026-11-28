#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Обучение и сохранение финальной SVM модели для предсказания беременности
На основе лучших результатов: Вариант 1 с class_weight='balanced'
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df):
    """Подготовка данных - такая же как в лучшем варианте"""
    
    # Заменяем запятые на точки во ВСЕХ числовых столбцах (кроме PMC и целевой)
    target_col = 'Pregnancy (ultrasound)'
    for col in df.columns:
        if col not in ['PMC', target_col]:  # Пропускаем PMC и целевую переменную
            # Пробуем конвертировать в числовой формат
            df[col] = df[col].astype(str).str.replace(',', '.').replace('', np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Удаляем столбец PMC (идентификатор)
    if 'PMC' in df.columns:
        df = df.drop('PMC', axis=1)
    
    # Обрабатываем целевую переменную (если есть)
    if target_col in df.columns:
        # Remove rows with missing values in target variable
        df = df.dropna(subset=[target_col])
        
        # Convert target variable to binary format
        def convert_pregnancy_target(value):
            if str(value) == '0':
                return 0
            elif str(value) == '1' or ('.' in str(value) and any(char.isdigit() for char in str(value))):
                return 1  # Any date means successful pregnancy
            else:
                return 0  # Default failure
        
        df[target_col] = df[target_col].apply(convert_pregnancy_target)
        
        X = df.drop(target_col, axis=1)
        y = df[target_col].astype(int)
        return X, y
    else:
        # If no target variable (file for prediction)
        return df, None

def train_final_model():
    """
    Train and save the production-ready SVM model for IVF pregnancy prediction.
    
    This function implements the complete training pipeline:
    1. Data loading and preprocessing
    2. Train/test split with stratification
    3. Feature preprocessing (imputation + scaling)
    4. SVM model training with balanced class weights
    5. Model evaluation and validation
    6. Complete pipeline serialization
    
    The model uses SVM with RBF kernel and balanced class weights to handle
    the inherent class imbalance in IVF success rates.
    
    Returns:
        dict: Complete model package ready for deployment
    """
    print("TRAINING FINAL SVM MODEL")
    print("="*50)
    
    
    # Step 1: Load training data
    print("Loading training data...")
    df = pd.read_csv('combined_data.csv', delimiter=';', decimal=',')
    print(f"Data loaded: {df.shape[0]} records")
    
    # Step 2: Data preparation and cleaning
    X, y = prepare_data(df.copy())
    print(f"Data prepared: {X.shape[0]} records, {X.shape[1]} features")
    print(f"Class distribution: {(y==0).sum()} failures, {(y==1).sum()} successes")
    
    # Step 3: Create train/test split with stratification
    # Stratification ensures balanced representation of both classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Step 4: Feature preprocessing pipeline
    print("\nData preprocessing...")
    
    # Missing value imputation using median (robust to outliers)
    imputer = SimpleImputer(strategy='median')
    X_train_filled = imputer.fit_transform(X_train)  # Fit on training data
    X_test_filled = imputer.transform(X_test)  # Apply to test data
    
    # Feature standardization (zero mean, unit variance)
    # Critical for SVM performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filled)  # Fit on training data
    X_test_scaled = scaler.transform(X_test_filled)  # Apply to test data
    
    print("Missing values filled with median")
    print("Data scaled")
    
    # Step 5: Train SVM model with optimal configuration
    print("\nTraining SVM model...")
    model = SVC(
        kernel='rbf',  # Radial Basis Function kernel for non-linear patterns
        class_weight='balanced',  # Handle class imbalance automatically
        random_state=42,  # Reproducible results
        probability=True  # Enable probability estimates for confidence scores
    )
    
    # Train on preprocessed training data
    model.fit(X_train_scaled, y_train)
    print("Model trained")
    
    # Step 6: Model evaluation on held-out test set
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # Calculate key performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    positive_predictions = (y_pred == 1).sum()
    true_positives = ((y_pred == 1) & (y_test == 1)).sum()
    recall = true_positives / (y_test == 1).sum()  # Sensitivity
    
    print(f"\nModel quality on test data:")
    print(f"   Accuracy: {accuracy:.3f}")
    print(f"   Positive predictions: {positive_predictions}")
    print(f"   True positives: {true_positives}")
    print(f"   Recall: {recall:.3f}")
    
    # Step 7: Package and serialize complete model pipeline
    print(f"\nSaving model...")
    
    # Create complete model package for deployment
    model_data = {
        'model': model,  # Trained SVM model
        'imputer': imputer,  # Fitted imputer for missing values
        'scaler': scaler,  # Fitted scaler for feature normalization
        'feature_names': list(X.columns),  # Feature order and names
        'model_info': {  # Performance metadata
            'accuracy': accuracy,
            'positive_predictions': positive_predictions,
            'true_positives': true_positives,
            'recall': recall,
            'test_size': len(y_test)
        }
    }
    
    # Save complete pipeline to pickle file
    with open('pregnancy_svm_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model saved to file: pregnancy_svm_model.pkl")
    print("\nModel ready for predictions!")
    
    return model_data

# ================================
# SCRIPT ENTRY POINT
# ================================

if __name__ == "__main__":
    # Execute training pipeline when script is run directly
    train_final_model()