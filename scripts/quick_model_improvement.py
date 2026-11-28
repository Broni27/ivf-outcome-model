#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced IVF Pregnancy Prediction Model Improvement Script

This script implements state-of-the-art machine learning techniques to significantly
improve IVF pregnancy prediction accuracy. It incorporates advanced feature engineering,
class balancing, and ensemble methods to achieve superior performance.

Key Improvements:
1. Advanced Feature Engineering:
   - Age-related risk factors
   - Blastocyst quality ratios
   - AMH (Anti-Müllerian Hormone) risk indicators
   
2. Class Imbalance Handling:
   - SMOTE (Synthetic Minority Oversampling Technique)
   - Balanced synthetic data generation
   
3. Advanced Models:
   - XGBoost with optimized hyperparameters
   - Random Forest with enhanced configuration
   - Cross-validation for robust evaluation
   
4. Comprehensive Evaluation:
   - F1-score optimization for medical applications
   - ROC-AUC for probability calibration
   - Feature importance analysis

Output:
- improved_pregnancy_model.pkl: Enhanced model package
- Detailed performance comparison with baseline
- Feature importance rankings

Author: IVF Prediction System
Version: 2.0 (Advanced)
"""

# Standard library imports
import warnings
import pickle

# Third-party scientific computing libraries
import pandas as pd
import numpy as np

# Scikit-learn machine learning components
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score

# Advanced machine learning libraries
import xgboost as xgb  # Gradient boosting framework
from imblearn.over_sampling import SMOTE  # Synthetic minority oversampling

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def quick_improve_model():
    """
    Execute advanced model improvement pipeline for IVF pregnancy prediction.
    
    This function implements a comprehensive enhancement strategy:
    1. Advanced data preprocessing with feature engineering
    2. SMOTE-based class balancing for better minority class learning
    3. Training of state-of-the-art ensemble models
    4. Rigorous cross-validation and performance evaluation
    5. Feature importance analysis for clinical insights
    6. Model comparison with baseline performance
    
    Returns:
        tuple: (best_model, scaler, imputer) - Complete model package
    """
    print("ADVANCED MODEL IMPROVEMENT PIPELINE")
    print("="*50)
    
    # Step 1: Load and prepare training data
    print("Loading and preparing data...")
    df = pd.read_csv('combined_data.csv', sep=';', decimal=',')
    
    # Convert target variable to binary classification format
    target_col = 'Pregnancy (ultrasound)'
    def convert_pregnancy_target(value):
        """
        Convert pregnancy outcome to binary classification.
        
        0: Failed pregnancy
        1: Successful pregnancy (includes any positive outcome or date)
        """
        if str(value) == '0':
            return 0  # Explicit failure
        elif str(value) == '1' or ('.' in str(value) and any(char.isdigit() for char in str(value))):
            return 1  # Success or date indicating pregnancy
        else:
            return 0  # Default to failure for ambiguous cases
    
    df[target_col] = df[target_col].apply(convert_pregnancy_target)
    
    # Remove patient identifier and clean data
    if 'PMC' in df.columns:
        df = df.drop('PMC', axis=1)  # Remove patient ID column
    df = df.dropna(subset=[target_col])  # Remove records with missing target
    
    # Split into features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col].astype(int)
    
    print(f"Data loaded: {X.shape[0]} records, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    # Step 2: Handle European decimal format
    print("\nFixing numeric format...")
    for col in X.columns:
        if X[col].dtype == 'object':
            # Convert European decimal format (comma) to standard (dot)
            X[col] = X[col].astype(str).str.replace(',', '.', regex=False)
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Step 3: Advanced feature engineering for enhanced prediction
    print("\nAdvanced feature engineering...")
    
    # Age-related features (critical for IVF success)
    if "Wife's age" in X.columns and "Husband's age" in X.columns:
        X['Age_Difference'] = X["Husband's age"] - X["Wife's age"]  # Partner age gap
        X['Average_Age'] = (X["Wife's age"] + X["Husband's age"]) / 2  # Couple average age
        X['Wife_Age_Risk'] = (X["Wife's age"] >= 35).astype(int)  # Advanced maternal age
    
    # Blastocyst quality features (embryo viability indicators)
    excellent_col = "Mature blastocyst  Excellent and good (AA, AB, BA, BB)"
    poor_col = "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)"
    
    if excellent_col in X.columns and poor_col in X.columns:
        X['Total_Blastocysts'] = X[excellent_col].fillna(0) + X[poor_col].fillna(0)
        X['Quality_Ratio'] = X[excellent_col].fillna(0) / (X['Total_Blastocysts'] + 1)  # Quality proportion
        X['Has_Excellent'] = (X[excellent_col] > 0).astype(int)  # Any high-quality embryos
    
    # AMH (Anti-Müllerian Hormone) features - ovarian reserve indicators
    if 'amh' in X.columns:
        X['AMH_Low'] = (X['amh'] < 1.0).astype(int)  # Low ovarian reserve flag
        X['AMH_Available'] = (~X['amh'].isna()).astype(int)  # Data availability flag
    
    print(f"Features enhanced: {X.shape[1]} total features")
    
    # Step 4: Handle missing values with robust imputation
    print("\nHandling missing values...")
    imputer = SimpleImputer(strategy='median')  # Median is robust to outliers
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    # Step 5: Address class imbalance with SMOTE
    print("\nBalancing classes with SMOTE...")
    # SMOTE generates synthetic minority class samples
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_imputed, y)
    
    print(f"Original distribution: {np.bincount(y)}")
    print(f"Balanced distribution: {np.bincount(y_balanced)}")
    
    # Step 6: Feature scaling for model optimization
    print("\n📏 Scaling features...")
    scaler = StandardScaler()  # Zero mean, unit variance
    X_scaled = scaler.fit_transform(X_balanced)
    
    # Step 7: Train state-of-the-art machine learning models
    print("\nTraining advanced models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_balanced, test_size=0.3, random_state=42, stratify=y_balanced
    )
    
    # Configure advanced models with optimized hyperparameters
    models = {
        'XGBoost_Improved': xgb.XGBClassifier(
            n_estimators=200,  # Sufficient trees for complex patterns
            max_depth=5,  # Prevent overfitting
            learning_rate=0.1,  # Balanced learning rate
            scale_pos_weight=1,  # Balanced with SMOTE
            random_state=42,  # Reproducible results
            eval_metric='logloss'  # Appropriate for binary classification
        ),
        'RandomForest_Improved': RandomForestClassifier(
            n_estimators=200,  # Large ensemble for stability
            max_depth=10,  # Sufficient depth for medical complexity
            min_samples_split=5,  # Prevent overfitting on small samples
            class_weight=None,  # Balanced with SMOTE
            random_state=42  # Reproducible results
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='f1')
        print(f"  CV F1: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
        
        # Train on full training set
        model.fit(X_train, y_train)
        
        # Test set evaluation
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'model': model,
            'f1_score': f1,
            'roc_auc': auc,
            'cv_f1': cv_scores.mean()
        }
        
        print(f"  Test F1: {f1:.3f}")
        print(f"  Test AUC: {auc:.3f}")
    
    # Step 8: Compare with baseline performance
    print("\nCOMPREHENSIVE PERFORMANCE COMPARISON")
    print("="*50)
    
    baseline_f1 = 0.322  # Current SVM F1 score from original model
    
    for name, result in results.items():
        improvement = result['f1_score'] - baseline_f1
        improvement_pct = (improvement / baseline_f1) * 100
        
        print(f"\n{name}:")
        print(f"  F1 Score: {result['f1_score']:.3f}")
        print(f"  ROC-AUC: {result['roc_auc']:.3f}")
        print(f"  Improvement: {improvement:+.3f} ({improvement_pct:+.1f}%)")
    
    # Step 9: Detailed evaluation of best performing model
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
    best_model = results[best_model_name]['model']
    
    print(f"\nBEST MODEL: {best_model_name}")
    print("="*50)
    
    y_pred_best = best_model.predict(X_test)
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_best))
    
    # Step 10: Clinical feature importance analysis
    if hasattr(best_model, 'feature_importances_'):
        print("\nTOP 10 MOST IMPORTANT CLINICAL FEATURES:")
        feature_names = X.columns
        importances = best_model.feature_importances_
        
        # Rank features by importance
        indices = np.argsort(importances)[::-1][:10]
        
        for i, idx in enumerate(indices):
            print(f"  {i+1:2d}. {feature_names[idx]:<40} {importances[idx]:.3f}")
    
    # Step 11: Package and save improved model for deployment
    model_package = {
        'model': best_model,  # Best performing trained model
        'scaler': scaler,  # Fitted feature scaler
        'imputer': imputer,  # Fitted missing value imputer
        'feature_names': X.columns.tolist(),  # Feature names and order
        'model_info': {  # Comprehensive model metadata
            'name': best_model_name,
            'f1_score': results[best_model_name]['f1_score'],
            'roc_auc': results[best_model_name]['roc_auc'],
            'improvement_over_baseline': results[best_model_name]['f1_score'] - baseline_f1,
            'features_used': X.shape[1],
            'training_records': len(X_balanced)
        }
    }
    
    # Serialize complete model package
    with open('improved_pregnancy_model.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\nEnhanced model saved as 'improved_pregnancy_model.pkl'")
    
    # Step 12: Final performance summary
    print(f"\nMODEL IMPROVEMENT SUMMARY")
    print("="*40)
    print(f"Baseline F1 Score: {baseline_f1:.3f}")
    print(f"Enhanced F1 Score: {results[best_model_name]['f1_score']:.3f}")
    print(f"Absolute Improvement: {results[best_model_name]['f1_score'] - baseline_f1:+.3f}")
    print(f"Relative Improvement: {((results[best_model_name]['f1_score'] - baseline_f1) / baseline_f1 * 100):+.1f}%")
    print(f"Model Deployed: {best_model_name}")
    
    return best_model, scaler, imputer

# ================================
# SCRIPT ENTRY POINT
# ================================

if __name__ == "__main__":
    # Execute advanced model improvement pipeline
    model, scaler, imputer = quick_improve_model()
