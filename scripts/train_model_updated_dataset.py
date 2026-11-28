#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Обучение модели предсказания беременности ЭКО на обновленном датасете
Training IVF Pregnancy Prediction Model on Updated Dataset

Этот скрипт обучает улучшенную модель машинного обучения для предсказания
успешности ЭКО на основе обновленного датасета combined_data_upd.csv

This script trains an improved machine learning model for IVF success prediction
based on the updated combined_data_upd.csv dataset.

Features:
1. Advanced feature engineering (age factors, quality metrics, AMH indicators)
2. Class balancing with SMOTE
3. Multiple advanced models (XGBoost, Random Forest, Gradient Boosting)
4. Comprehensive evaluation and validation
5. Feature importance analysis
"""

# Standard library imports
import os
import sys
import warnings
import pickle
from datetime import datetime

# Third-party scientific computing libraries
import pandas as pd
import numpy as np

# Scikit-learn machine learning components
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, 
    f1_score, 
    roc_auc_score, 
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score
)

# Advanced machine learning libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("WARNING: XGBoost not available. Install with: pip install xgboost")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("WARNING: SMOTE not available. Install with: pip install imbalanced-learn")

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def load_and_prepare_data(file_path='data/combined_data_upd.csv'):
    """
    Load and prepare the updated IVF dataset.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        tuple: (X, y, feature_names) - Features, target, and feature names
    """
    print("="*60)
    print("LOADING AND PREPARING DATA")
    print("="*60)
    
    # Load data with proper delimiter and decimal separator
    print(f"Loading data from: {file_path}")
    df = pd.read_csv(file_path, delimiter=';', decimal=',')
    print(f"[OK] Data loaded: {df.shape[0]} records, {df.shape[1]} columns")
    
    # Display basic information
    print(f"\nDataset columns:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:2d}. {col}")
    
    # Convert target variable to binary classification format
    target_col = 'Pregnancy (ultrasound)'
    
    def convert_pregnancy_target(value):
        """
        Convert pregnancy outcome to binary classification.
        0: Failed pregnancy
        1: Successful pregnancy
        """
        value_str = str(value).strip()
        if value_str == '0':
            return 0
        elif value_str == '1':
            return 1
        elif '.' in value_str and any(c.isdigit() for c in value_str):
            # Date format indicates pregnancy
            return 1
        else:
            return 0
    
    df[target_col] = df[target_col].apply(convert_pregnancy_target)
    
    # Remove patient identifier
    if 'PMC' in df.columns:
        df = df.drop('PMC', axis=1)
        print(f"[OK] Removed patient ID column (PMC)")
    
    # Remove records with missing target
    original_count = len(df)
    df = df.dropna(subset=[target_col])
    removed_count = original_count - len(df)
    if removed_count > 0:
        print(f"[OK] Removed {removed_count} records with missing target")
    
    # Split into features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col].astype(int)
    
    # Fix numeric format (European comma to dot)
    print(f"\nConverting numeric formats...")
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = X[col].astype(str).str.replace(',', '.', regex=False)
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    print(f"[OK] All columns converted to numeric format")
    
    # Display class distribution
    class_counts = y.value_counts().sort_index()
    print(f"\nClass distribution:")
    print(f"  Failed (0):     {class_counts[0]:4d} ({class_counts[0]/len(y)*100:.1f}%)")
    print(f"  Successful (1): {class_counts[1]:4d} ({class_counts[1]/len(y)*100:.1f}%)")
    print(f"  Total:          {len(y):4d}")
    
    return X, y


def engineer_features(X):
    """
    Create advanced engineered features for improved prediction.
    
    Args:
        X: DataFrame with original features
        
    Returns:
        DataFrame: Enhanced feature set
    """
    print("\n" + "="*60)
    print("FEATURE ENGINEERING")
    print("="*60)
    
    X_enhanced = X.copy()
    features_added = []
    
    # 1. Age-related features (critical for IVF success)
    if "Wife's age" in X.columns:
        # Advanced maternal age risk (>35 years)
        X_enhanced['Wife_Age_Risk_35'] = (X["Wife's age"] >= 35).astype(int)
        features_added.append('Wife_Age_Risk_35')
        
        # Very high risk (>40 years)
        X_enhanced['Wife_Age_Risk_40'] = (X["Wife's age"] >= 40).astype(int)
        features_added.append('Wife_Age_Risk_40')
        
        # Optimal age range (25-35)
        X_enhanced['Wife_Optimal_Age'] = ((X["Wife's age"] >= 25) & (X["Wife's age"] <= 35)).astype(int)
        features_added.append('Wife_Optimal_Age')
    
    if "Husband's age" in X.columns and "Wife's age" in X.columns:
        # Age difference between partners
        X_enhanced['Age_Difference'] = X["Husband's age"] - X["Wife's age"]
        features_added.append('Age_Difference')
        
        # Average couple age
        X_enhanced['Average_Age'] = (X["Wife's age"] + X["Husband's age"]) / 2
        features_added.append('Average_Age')
        
        # Both partners in optimal range
        X_enhanced['Both_Optimal_Age'] = (
            (X["Wife's age"] >= 25) & (X["Wife's age"] <= 35) &
            (X["Husband's age"] >= 25) & (X["Husband's age"] <= 45)
        ).astype(int)
        features_added.append('Both_Optimal_Age')
    
    # 2. Blastocyst quality features (embryo viability indicators)
    excellent_col = "Mature blastocyst  Excellent and good (AA, AB, BA, BB)"
    poor_col = "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)"
    
    if excellent_col in X.columns and poor_col in X.columns:
        # Total embryos available
        X_enhanced['Total_Blastocysts'] = X[excellent_col].fillna(0) + X[poor_col].fillna(0)
        features_added.append('Total_Blastocysts')
        
        # Quality ratio (proportion of excellent embryos)
        X_enhanced['Quality_Ratio'] = X[excellent_col].fillna(0) / (X_enhanced['Total_Blastocysts'] + 1)
        features_added.append('Quality_Ratio')
        
        # Has any excellent quality embryos
        X_enhanced['Has_Excellent'] = (X[excellent_col] > 0).astype(int)
        features_added.append('Has_Excellent')
        
        # Has multiple excellent embryos
        X_enhanced['Multiple_Excellent'] = (X[excellent_col] >= 2).astype(int)
        features_added.append('Multiple_Excellent')
        
        # Only poor quality embryos available
        X_enhanced['Only_Poor'] = ((X[excellent_col].fillna(0) == 0) & (X[poor_col].fillna(0) > 0)).astype(int)
        features_added.append('Only_Poor')
    
    # 3. AMH (Anti-Müllerian Hormone) features - ovarian reserve indicators
    if 'amh' in X.columns:
        # Low ovarian reserve (<1.0 ng/mL)
        X_enhanced['AMH_Low'] = (X['amh'] < 1.0).astype(int)
        features_added.append('AMH_Low')
        
        # Very low reserve (<0.5 ng/mL)
        X_enhanced['AMH_Very_Low'] = (X['amh'] < 0.5).astype(int)
        features_added.append('AMH_Very_Low')
        
        # Optimal range (1.0-4.0 ng/mL)
        X_enhanced['AMH_Optimal'] = ((X['amh'] >= 1.0) & (X['amh'] <= 4.0)).astype(int)
        features_added.append('AMH_Optimal')
        
        # AMH data available
        X_enhanced['AMH_Available'] = (~X['amh'].isna()).astype(int)
        features_added.append('AMH_Available')
    
    # 4. BMI features
    if 'BMI' in X.columns:
        # Underweight (<18.5)
        X_enhanced['BMI_Underweight'] = (X['BMI'] < 18.5).astype(int)
        features_added.append('BMI_Underweight')
        
        # Normal weight (18.5-24.9)
        X_enhanced['BMI_Normal'] = ((X['BMI'] >= 18.5) & (X['BMI'] < 25)).astype(int)
        features_added.append('BMI_Normal')
        
        # Overweight (25-29.9)
        X_enhanced['BMI_Overweight'] = ((X['BMI'] >= 25) & (X['BMI'] < 30)).astype(int)
        features_added.append('BMI_Overweight')
        
        # Obese (≥30)
        X_enhanced['BMI_Obese'] = (X['BMI'] >= 30).astype(int)
        features_added.append('BMI_Obese')
    
    # 5. Endometrial thickness features
    if 'Endometrial thickness on day of hCG' in X.columns:
        # Optimal thickness (≥8mm)
        X_enhanced['Endo_Optimal'] = (X['Endometrial thickness on day of hCG'] >= 8).astype(int)
        features_added.append('Endo_Optimal')
        
        # Thin endometrium (<7mm)
        X_enhanced['Endo_Thin'] = (X['Endometrial thickness on day of hCG'] < 7).astype(int)
        features_added.append('Endo_Thin')
    
    # 6. Follicle count features
    if 'Number of follicles (ultrasound protocol)' in X.columns:
        # Good response (≥10 follicles)
        X_enhanced['Follicles_Good'] = (X['Number of follicles (ultrasound protocol)'] >= 10).astype(int)
        features_added.append('Follicles_Good')
        
        # Poor response (<5 follicles)
        X_enhanced['Follicles_Poor'] = (X['Number of follicles (ultrasound protocol)'] < 5).astype(int)
        features_added.append('Follicles_Poor')
        
        # Optimal range (10-20)
        X_enhanced['Follicles_Optimal'] = (
            (X['Number of follicles (ultrasound protocol)'] >= 10) & 
            (X['Number of follicles (ultrasound protocol)'] <= 20)
        ).astype(int)
        features_added.append('Follicles_Optimal')
    
    print(f"[OK] Created {len(features_added)} new features:")
    for i, feat in enumerate(features_added, 1):
        print(f"  {i:2d}. {feat}")
    print(f"\nTotal features: {X_enhanced.shape[1]} (original: {X.shape[1]})")
    
    return X_enhanced


def train_models(X, y, use_smote=True):
    """
    Train multiple advanced models and select the best one.
    
    Args:
        X: Feature matrix
        y: Target vector
        use_smote: Whether to use SMOTE for class balancing
        
    Returns:
        dict: Complete model package with best model and preprocessing
    """
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Step 1: Handle missing values
    print("\nHandling missing values...")
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X), 
        columns=X.columns, 
        index=X.index
    )
    missing_counts = X.isna().sum().sum()
    print(f"[OK] Imputed {missing_counts} missing values with median strategy")
    
    # Step 2: Class balancing with SMOTE (if available)
    if use_smote and SMOTE_AVAILABLE:
        print("\nBalancing classes with SMOTE...")
        original_dist = np.bincount(y)
        smote = SMOTE(random_state=42)
        X_balanced, y_balanced = smote.fit_resample(X_imputed, y)
        balanced_dist = np.bincount(y_balanced)
        
        print(f"  Original: Class 0={original_dist[0]}, Class 1={original_dist[1]}")
        print(f"  Balanced: Class 0={balanced_dist[0]}, Class 1={balanced_dist[1]}")
        print(f"[OK] Dataset balanced: {len(X_balanced)} total samples")
    else:
        X_balanced = X_imputed
        y_balanced = y
        if use_smote and not SMOTE_AVAILABLE:
            print("[WARNING] SMOTE not available, proceeding without class balancing")
    
    # Step 3: Feature scaling
    print("\nScaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_balanced)
    print(f"[OK] Features standardized (zero mean, unit variance)")
    
    # Step 4: Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_balanced, 
        test_size=0.25, 
        random_state=42, 
        stratify=y_balanced
    )
    print(f"\nData split:")
    print(f"  Training:   {len(X_train)} samples")
    print(f"  Testing:    {len(X_test)} samples")
    
    # Step 5: Configure models
    models = {}
    
    # XGBoost (if available)
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
    
    # Random Forest
    models['RandomForest'] = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    # Gradient Boosting
    models['GradientBoosting'] = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    )
    
    # Step 6: Train and evaluate models
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{name}:")
        print("-" * 40)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print(f"  Cross-validation F1: {cv_mean:.4f} (±{cv_std:.4f})")
        
        # Train on full training set
        model.fit(X_train, y_train)
        
        # Test set predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': auc,
            'cv_f1_mean': cv_mean,
            'cv_f1_std': cv_std,
            'confusion_matrix': cm,
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn
        }
        
        print(f"  Test Accuracy:  {accuracy:.4f}")
        print(f"  Test Precision: {precision:.4f}")
        print(f"  Test Recall:    {recall:.4f}")
        print(f"  Test F1:        {f1:.4f}")
        print(f"  Test ROC-AUC:   {auc:.4f}")
        print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    # Step 7: Select best model (by F1 score)
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
    best_result = results[best_model_name]
    best_model = best_result['model']
    
    print("\n" + "="*60)
    print("BEST MODEL SELECTED")
    print("="*60)
    print(f"\nModel: {best_model_name}")
    print(f"F1 Score: {best_result['f1_score']:.4f}")
    print(f"ROC-AUC:  {best_result['roc_auc']:.4f}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")
    
    # Step 8: Detailed classification report
    y_pred_best = best_model.predict(X_test)
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_best, target_names=['Failed', 'Successful']))
    
    # Step 9: Feature importance analysis
    if hasattr(best_model, 'feature_importances_'):
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*60)
        
        feature_names = X.columns
        importances = best_model.feature_importances_
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
        
        print("\nTop 15 Most Important Features:")
        for i in range(min(15, len(indices))):
            idx = indices[i]
            print(f"  {i+1:2d}. {feature_names[idx]:<50} {importances[idx]:.4f}")
    
    # Step 10: Package model for deployment
    model_package = {
        'model': best_model,
        'scaler': scaler,
        'imputer': imputer,
        'feature_names': X.columns.tolist(),
        'model_info': {
            'name': best_model_name,
            'accuracy': best_result['accuracy'],
            'precision': best_result['precision'],
            'recall': best_result['recall'],
            'f1_score': best_result['f1_score'],
            'roc_auc': best_result['roc_auc'],
            'cv_f1_mean': best_result['cv_f1_mean'],
            'cv_f1_std': best_result['cv_f1_std'],
            'features_count': len(X.columns),
            'training_samples': len(X_balanced),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'confusion_matrix': {
                'true_positives': int(best_result['true_positives']),
                'false_positives': int(best_result['false_positives']),
                'true_negatives': int(best_result['true_negatives']),
                'false_negatives': int(best_result['false_negatives'])
            }
        },
        'all_results': {name: {
            'f1_score': res['f1_score'],
            'roc_auc': res['roc_auc'],
            'accuracy': res['accuracy']
        } for name, res in results.items()}
    }
    
    return model_package


def main():
    """
    Main training pipeline.
    """
    print("\n")
    print("="*60)
    print("IVF PREGNANCY PREDICTION MODEL TRAINING")
    print("Updated Dataset: combined_data_upd.csv")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Step 1: Load and prepare data
    X, y = load_and_prepare_data('data/combined_data_upd.csv')
    
    # Step 2: Feature engineering
    X_enhanced = engineer_features(X)
    
    # Step 3: Train models
    model_package = train_models(X_enhanced, y, use_smote=True)
    
    # Step 4: Save model
    output_path = 'models/pregnancy_model_updated.pkl'
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print("\n" + "="*60)
    print("MODEL SAVED")
    print("="*60)
    print(f"Location: {output_path}")
    print(f"Size: {os.path.getsize(output_path) / 1024:.2f} KB")
    
    # Print summary
    info = model_package['model_info']
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"Model Type:        {info['name']}")
    print(f"Total Features:    {info['features_count']}")
    print(f"Training Samples:  {info['training_samples']}")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:        {info['accuracy']:.4f}")
    print(f"  Precision:       {info['precision']:.4f}")
    print(f"  Recall:          {info['recall']:.4f}")
    print(f"  F1 Score:        {info['f1_score']:.4f}")
    print(f"  ROC-AUC:         {info['roc_auc']:.4f}")
    print(f"  CV F1:           {info['cv_f1_mean']:.4f} (±{info['cv_f1_std']:.4f})")
    print(f"\nConfusion Matrix:")
    cm = info['confusion_matrix']
    print(f"  True Positives:  {cm['true_positives']}")
    print(f"  False Positives: {cm['false_positives']}")
    print(f"  True Negatives:  {cm['true_negatives']}")
    print(f"  False Negatives: {cm['false_negatives']}")
    
    print("\n" + "="*60)
    print("[SUCCESS] TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    return model_package


if __name__ == "__main__":
    # Execute training pipeline
    model_package = main()

