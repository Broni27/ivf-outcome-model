#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a third IVF model on data/combined_data_upd.csv without touching the old ones.

This is not a 70/20/10 split. A third slice does not add cases and does not raise
accuracy; it only makes the final estimate noisier. The previous model also fit
the imputer, the scaler and SMOTE on the whole table before the split, so its
78% test score includes synthetic neighbours of the test rows.

Protocol here:
- same features as pregnancy_model_updated.pkl
- stratified 80% train / 20% locked test
- model choice by 5-fold ROC-AUC inside the training part only
- imputer, scaler and SMOTE fit on training rows only
- the 20% test is scored once, after the model is chosen
"""

import os
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from train_model_updated_dataset import (  # noqa: E402
    SMOTE_AVAILABLE,
    XGBOOST_AVAILABLE,
    engineer_features,
    load_and_prepare_data,
)

if XGBOOST_AVAILABLE:
    import xgboost as xgb

if SMOTE_AVAILABLE:
    from imblearn.over_sampling import SMOTE


def _positive_weight(y):
    y = np.asarray(y).astype(int)
    positives = max(int((y == 1).sum()), 1)
    negatives = int((y == 0).sum())
    return negatives / positives


def _make_xgb(y, balanced=False):
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=_positive_weight(y) if balanced else 1.0,
        random_state=42,
        eval_metric='logloss',
        n_jobs=-1,
    )


def _candidates():
    """Model builders. Each receives the real training labels, before SMOTE."""
    specs = []
    if XGBOOST_AVAILABLE:
        specs.append({
            'name': 'XGBoost_scale_pos_weight',
            'smote': False,
            'builder': lambda y: _make_xgb(y, balanced=True),
        })
        if SMOTE_AVAILABLE:
            specs.append({
                'name': 'XGBoost_SMOTE',
                'smote': True,
                'builder': lambda y: _make_xgb(y, balanced=False),
            })
    specs.append({
        'name': 'RandomForest_balanced',
        'smote': False,
        'builder': lambda y: RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
    })
    if SMOTE_AVAILABLE:
        specs.append({
            'name': 'GradientBoosting_SMOTE',
            'smote': True,
            'builder': lambda y: GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42,
            ),
        })
    return specs


def _fit_preprocess(X_train, y_train, use_smote):
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_fit, y_fit = X_train_scaled, np.asarray(y_train).astype(int)
    if use_smote:
        X_fit, y_fit = SMOTE(random_state=42).fit_resample(X_train_scaled, y_fit)
    return imputer, scaler, X_fit, y_fit


def _transform(imputer, scaler, X):
    return scaler.transform(imputer.transform(X))


def _score_split(spec, X_train, y_train, X_val, y_val):
    imputer, scaler, X_fit, y_fit = _fit_preprocess(X_train, y_train, spec['smote'])
    model = spec['builder'](y_train)
    model.fit(X_fit, y_fit)
    proba = model.predict_proba(_transform(imputer, scaler, X_val))[:, 1]
    pred = (proba >= 0.5).astype(int)
    y_val = np.asarray(y_val).astype(int)
    return {
        'roc_auc': roc_auc_score(y_val, proba),
        'f1': f1_score(y_val, pred, zero_division=0),
        'model': model,
        'imputer': imputer,
        'scaler': scaler,
        'proba': proba,
        'pred': pred,
    }


def cross_validate(spec, X, y):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs, f1s = [], []
    for train_idx, val_idx in splitter.split(X, y):
        scored = _score_split(
            spec,
            X.iloc[train_idx],
            y.iloc[train_idx],
            X.iloc[val_idx],
            y.iloc[val_idx],
        )
        aucs.append(scored['roc_auc'])
        f1s.append(scored['f1'])
    return {
        'roc_auc_mean': float(np.mean(aucs)),
        'roc_auc_std': float(np.std(aucs)),
        'f1_mean': float(np.mean(f1s)),
        'f1_std': float(np.std(f1s)),
    }


def leaky_reference_auc(X, y):
    """Reproduce the old protocol once, so the saved 78% can be compared."""
    if not (XGBOOST_AVAILABLE and SMOTE_AVAILABLE):
        return None
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)
    X_bal, y_bal = SMOTE(random_state=42).fit_resample(X_imp, np.asarray(y).astype(int))
    X_scaled = StandardScaler().fit_transform(X_bal)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_bal, test_size=0.25, random_state=42, stratify=y_bal
    )
    model = _make_xgb(y_train, balanced=False)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    return {
        'roc_auc': float(roc_auc_score(y_test, proba)),
        'f1': float(f1_score(y_test, pred)),
        'accuracy': float(accuracy_score(y_test, pred)),
        'test_rows': int(len(y_test)),
        'note': 'SMOTE and scaling were fit on all rows before the split, including test rows',
    }


def metrics_at_half(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    y_true = np.asarray(y_true).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        'accuracy': float(accuracy_score(y_true, pred)),
        'precision': float(precision_score(y_true, pred, zero_division=0)),
        'recall': float(recall_score(y_true, pred, zero_division=0)),
        'f1_score': float(f1_score(y_true, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, proba)),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'true_negatives': int(tn),
        'false_negatives': int(fn),
    }


def main():
    os.chdir(ROOT)
    print('=' * 60)
    print('V3 HOLDOUT TRAINING')
    print('data/combined_data_upd.csv')
    print('80% train / 20% locked test, stratified')
    print('=' * 60)

    X, y = load_and_prepare_data('data/combined_data_upd.csv')
    X = engineer_features(X)
    y = y.loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print('\nLocked split on real patients, before any resampling:')
    print(f'  Train: {len(y_train)}  (positives {(y_train == 1).sum()})')
    print(f'  Test:  {len(y_test)}  (positives {(y_test == 1).sum()})')

    results = {}
    for spec in _candidates():
        print(f"\nCross-validating {spec['name']}...")
        cv = cross_validate(spec, X_train, y_train)
        results[spec['name']] = {**spec, **cv}
        print(
            f"  CV ROC-AUC {cv['roc_auc_mean']:.4f} (+/- {cv['roc_auc_std']:.4f})"
            f"   CV F1 {cv['f1_mean']:.4f} (+/- {cv['f1_std']:.4f})"
        )

    best_name = max(results, key=lambda name: results[name]['roc_auc_mean'])
    best = results[best_name]
    print(f'\nSelected by training CV ROC-AUC: {best_name}')

    final = _score_split(best, X_train, y_train, X_test, y_test)
    test_metrics = metrics_at_half(y_test, final['proba'])
    print('\nLocked test, scored once:')
    for key in ('accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'):
        print(f"  {key:12} {test_metrics[key]:.4f}")
    print(
        '  confusion    '
        f"TN={test_metrics['true_negatives']} FP={test_metrics['false_positives']} "
        f"FN={test_metrics['false_negatives']} TP={test_metrics['true_positives']}"
    )

    majority_accuracy = float((y_test == 0).mean())
    print(f"  majority-class accuracy (always failure): {majority_accuracy:.4f}")

    print('\nOld protocol, for comparison only (this model is not saved):')
    leaky = leaky_reference_auc(X, y)
    if leaky:
        print(
            f"  leaky test ROC-AUC {leaky['roc_auc']:.4f}  "
            f"F1 {leaky['f1']:.4f}  accuracy {leaky['accuracy']:.4f}"
        )
    else:
        print('  skipped: XGBoost or SMOTE is not installed')

    model_package = {
        'model': final['model'],
        'scaler': final['scaler'],
        'imputer': final['imputer'],
        'feature_names': X.columns.tolist(),
        'model_info': {
            'name': best_name,
            'accuracy': test_metrics['accuracy'],
            'precision': test_metrics['precision'],
            'recall': test_metrics['recall'],
            'f1_score': test_metrics['f1_score'],
            'roc_auc': test_metrics['roc_auc'],
            'cv_f1_mean': best['f1_mean'],
            'cv_f1_std': best['f1_std'],
            'cv_roc_auc_mean': best['roc_auc_mean'],
            'cv_roc_auc_std': best['roc_auc_std'],
            'features_count': int(X.shape[1]),
            'training_samples': int(len(y_train)),
            'test_samples': int(len(y_test)),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'split': 'stratified 80/20, random_state=42',
            'balancing': 'SMOTE on training rows only' if best['smote'] else 'class weight on training rows only',
            'confusion_matrix': {
                'true_positives': test_metrics['true_positives'],
                'false_positives': test_metrics['false_positives'],
                'true_negatives': test_metrics['true_negatives'],
                'false_negatives': test_metrics['false_negatives'],
            },
            'majority_class_accuracy': majority_accuracy,
            'leaky_protocol_reference': leaky,
        },
        'all_results': {
            name: {
                'cv_roc_auc': item['roc_auc_mean'],
                'cv_f1': item['f1_mean'],
            }
            for name, item in results.items()
        },
    }

    output_path = ROOT / 'models' / 'pregnancy_model_v3.pkl'
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'wb') as handle:
        pickle.dump(model_package, handle)
    print(f'\nSaved {output_path} ({output_path.stat().st_size / 1024:.1f} KB)')
    print('Existing models were left in place.')
    return model_package


if __name__ == '__main__':
    main()
