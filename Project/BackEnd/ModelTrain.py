import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report,
    precision_recall_curve
)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from xgboost import XGBClassifier       
from sklearn.utils.class_weight import compute_sample_weight

# === Load data ===
train_df = pd.read_csv('DataSet/framingham_train.csv')
valid_df = pd.read_csv('DataSet/framingham_valid.csv')
test_df = pd.read_csv('DataSet/framingham_test.csv')

feature_cols = [col for col in train_df.columns if col != 'tenyearchd']

X_train = train_df[feature_cols]
y_train = train_df['tenyearchd']
pos_weight = float(((y_train == 0).sum()) / max((y_train == 1).sum(), 1))
X_valid = valid_df[feature_cols]
y_valid = valid_df['tenyearchd']
X_test = test_df[feature_cols]
y_test = test_df['tenyearchd']

# === Impute missing values (median) ===
imputer = SimpleImputer(strategy='median')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_cols)
X_valid = pd.DataFrame(imputer.transform(X_valid), columns=feature_cols)
X_test = pd.DataFrame(imputer.transform(X_test), columns=feature_cols)

# === Create balanced training set (SMOTE + Tomek links) ===
resampler = SMOTETomek(random_state=42)
X_train_bal, y_train_bal = resampler.fit_resample(X_train, y_train)
X_train_bal = pd.DataFrame(X_train_bal, columns=feature_cols)
y_train_bal = pd.Series(y_train_bal, name='tenyearchd')

# === Standardize (separate scalers for balanced vs original) ===
scaler_bal = StandardScaler().fit(X_train_bal)
X_train_bal_std = scaler_bal.transform(X_train_bal)
X_valid_bal_std = scaler_bal.transform(X_valid)
X_test_bal_std = scaler_bal.transform(X_test)

scaler_orig = StandardScaler().fit(X_train)
X_train_orig_std = scaler_orig.transform(X_train)
X_valid_orig_std = scaler_orig.transform(X_valid)
X_test_orig_std = scaler_orig.transform(X_test)

# === Define models with training configuration ===
neg, pos = ((y_train == 0).sum(), (y_train == 1).sum())
scale_pos_weight = neg / pos

models_info = [
    {
        'name': 'Logistic Regression',
        'estimator': LogisticRegression(
            class_weight='balanced',
            solver='liblinear',
            C=0.5,
            max_iter=5000,
            random_state=42
        ),
        'use_scaled': True,
        'train_data': 'balanced'
    },
    {
        'name': 'Logistic Regression (SMOTE)',
        'estimator': LogisticRegression(
            class_weight=None,
            solver='liblinear',
            C=0.5,
            max_iter=5000,
            random_state=42
        ),
        'use_scaled': True,
        'train_data': 'original',
        'resample': 'smote'
    },
    {
        'name': 'Random Forest',
        'estimator': RandomForestClassifier(
            n_estimators=600,
            max_depth=8,
            min_samples_leaf=25,
            class_weight='balanced',
            random_state=42
        ),
        'use_scaled': False,
        'train_data': 'balanced'
    },
    {
        'name': 'Balanced Random Forest',
        'estimator': BalancedRandomForestClassifier(
            n_estimators=600,
            max_depth=8,
            min_samples_leaf=25,
            random_state=42
        ),
        'use_scaled': False,
        'train_data': 'original'
    },
    {
        'name': 'EasyEnsemble',
        'estimator': EasyEnsembleClassifier(
            n_estimators=50,
            random_state=42
        ),
        'use_scaled': False,
        'train_data': 'original'
    },
    {
        'name': 'Decision Tree',
        'estimator': DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=35,
            class_weight='balanced',
            random_state=42
        ),
        'use_scaled': False,
        'train_data': 'balanced'
    },
    {
        'name': 'HistGradientBoosting',
        'estimator': HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_depth=5,
            max_iter=450,
            random_state=42
        ),
        'use_scaled': False,
        'train_data': 'balanced',
        'use_sample_weight': True
    },
    {
        'name': 'XGBoost',
        'estimator': XGBClassifier(
            n_estimators=700,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            gamma=0.5,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=42,
            tree_method='hist'
        ),
        'use_scaled': False,
        'train_data': 'balanced'
    },
    {
        'name': 'KNN (k=15)',
        'estimator': KNeighborsClassifier(
            n_neighbors=15,
            weights='distance'
        ),
        'use_scaled': True,
        'train_data': 'original',
        'resample': 'smote'
    },
    {
        'name': 'SVC',
        'estimator': SVC(
            kernel='rbf',
            C=1.5,
            gamma='scale',
            probability=True,
            class_weight='balanced',
            random_state=42
        ),
        'use_scaled': True,
        'train_data': 'balanced'
    }
]

MODEL_DIR = 'Model'
RESULT_DIR = 'Result'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

roc_dict = {}
summary_rows = []
threshold_dict = {}
trained_models = {}
pred_output = {'y_true': y_test.values}

for info in models_info:
    name = info['name']
    resample_flag = info.get('resample')
    model = info['estimator']
    use_scaled = info['use_scaled']

    data_view = info.get('train_data', 'balanced')
    if data_view == 'balanced':
        if use_scaled:
            X_tr = X_train_bal_std
            X_va = X_valid_bal_std
            X_te = X_test_bal_std
        else:
            X_tr = X_train_bal.values
            X_va = X_valid.values
            X_te = X_test.values
        y_base = y_train_bal
    else:
        if use_scaled:
            X_tr = X_train_orig_std
            X_va = X_valid_orig_std
            X_te = X_test_orig_std
        else:
            X_tr = X_train.values
            X_va = X_valid.values
            X_te = X_test.values
        y_base = y_train

    y_tr = y_base.copy()
    if resample_flag == 'smote':
        sm = SMOTE(random_state=42)
        X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

    fit_kwargs = {}
    if info.get('use_sample_weight'):
        sample_w = compute_sample_weight(class_weight='balanced', y=y_tr)
        fit_kwargs['sample_weight'] = sample_w

    model.fit(X_tr, y_tr, **fit_kwargs)
    trained_models[name] = model

    if hasattr(model, 'predict_proba'):
        y_val_prob = model.predict_proba(X_va)[:, 1]
        y_test_prob = model.predict_proba(X_te)[:, 1]
    else:
        y_val_prob = model.decision_function(X_va)
        y_test_prob = model.decision_function(X_te)

    # Optimize threshold on validation to maximize Recall (with minimum precision constraint)
    # Minimum precision to avoid predicting all positive
    MIN_PRECISION = 0.2
    if y_val_prob is not None:
        precision, recall, thresh = precision_recall_curve(y_valid, y_val_prob)
        if len(thresh) == 0:
            best_threshold = 0.5
        else:
            # Filter by minimum precision constraint
            prec_arr = precision[1:]  # precision[0] is always 1.0, skip it
            rec_arr = recall[1:]      # recall[0] is always 1.0, skip it
            valid_mask = prec_arr >= MIN_PRECISION
            
            if valid_mask.any():
                # Maximize Recall among thresholds meeting minimum precision
                best_idx = np.argmax(rec_arr * valid_mask)
            else:
                # If no threshold meets minimum precision, use F1 as fallback
                f1_vals = 2 * prec_arr * rec_arr / np.clip(prec_arr + rec_arr, a_min=1e-9, a_max=None)
                best_idx = np.argmax(f1_vals)
            best_threshold = thresh[best_idx]
        threshold_dict[name] = float(best_threshold)
    else:
        threshold_dict[name] = 0.5 # Default if no probabilities

    if y_val_prob is not None:
        y_val_pred = (y_val_prob >= best_threshold).astype(int)
        y_test_pred = (y_test_prob >= best_threshold).astype(int)
    else:
        y_val_pred = None
        y_test_pred = None

    # Reporting
    if y_val_pred is not None:
        print(f"\n==== {name.upper()} (VALID SET) ====")
        print(classification_report(y_valid, y_val_pred, digits=3))
        print('F1 (val):', f1_score(y_valid, y_val_pred))
        print('Precision (val):', precision_score(y_valid, y_val_pred, zero_division=0))
        print('Recall (val):', recall_score(y_valid, y_val_pred, zero_division=0))
        print('ROC-AUC (val):', roc_auc_score(y_valid, y_val_prob))
        print('Confusion matrix (val):\n', confusion_matrix(y_valid, y_val_pred))

    if y_test_pred is not None:
        print(f"\n==== {name.upper()} (TEST SET) ====")
        print(classification_report(y_test, y_test_pred, digits=3))
        precision_test = precision_score(y_test, y_test_pred, zero_division=0)
        recall_test = recall_score(y_test, y_test_pred, zero_division=0)
        f1_test = f1_score(y_test, y_test_pred)
        roc_auc_test = roc_auc_score(y_test, y_test_prob)
        print('Precision (test):', precision_test)
        print('Recall (test):', recall_test)
        print('F1 (test):', f1_test)
        print('ROC-AUC (test):', roc_auc_test)
        print('Confusion matrix (test):\n', confusion_matrix(y_test, y_test_pred))

        # Summary row
        summary_rows.append({
            'Model': name,
            'Threshold': round(best_threshold, 4),
            'Precision (test)': round(precision_test, 3),
            'Recall (test)': round(recall_test, 3),
            'F1 Score (test)': round(f1_test, 3),
            'ROC-AUC (test)': round(roc_auc_test, 3)
        })

        # ROC curve data
        if y_test_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_test_prob)
            roc_dict[name] = (fpr, tpr, roc_auc_test)
        else:
            roc_dict[name] = (None, None, roc_auc_test) # No ROC curve data

        # Save confusion matrix per model
        if y_test_pred is not None:
            plt.figure(figsize=(4.2, 3.6))
            sns.heatmap(confusion_matrix(y_test, y_test_pred), annot=True, fmt='d', cmap='Blues')
            plt.title(f'{name} (Test)')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.savefig(f'{RESULT_DIR}/confusion_matrix_{name.replace(" ", "_").lower()}.png', dpi=250)
            plt.close()

        pred_output[f'{name}_pred'] = y_test_pred
        pred_output[f'{name}_prob'] = y_test_prob

# === Save primary models & scaler ===
joblib.dump(trained_models['Logistic Regression'], os.path.join(MODEL_DIR, 'lr_model.pkl'))
joblib.dump(trained_models['Random Forest'], os.path.join(MODEL_DIR, 'rf_model.pkl'))
if 'Decision Tree' in trained_models:
    joblib.dump(trained_models['Decision Tree'], os.path.join(MODEL_DIR, 'dt_model.pkl'))
if 'HistGradientBoosting' in trained_models:
    joblib.dump(trained_models['HistGradientBoosting'], os.path.join(MODEL_DIR, 'hgb_model.pkl'))
if 'KNN (k=15)' in trained_models:
    joblib.dump(trained_models['KNN (k=15)'], os.path.join(MODEL_DIR, 'knn_model.pkl'))
joblib.dump(scaler_bal, os.path.join(MODEL_DIR, 'scaler_bal.pkl'))
joblib.dump(scaler_orig, os.path.join(MODEL_DIR, 'scaler_orig.pkl'))
joblib.dump(imputer, os.path.join(MODEL_DIR, 'imputer.pkl'))

# === ROC Curve combined ===
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc_score) in roc_dict.items():
    if fpr is not None:
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc_score:.2f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Test set)')
plt.legend()
plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/roc_curve.png', dpi=250)
plt.close()

# === Save predictions CSV ===
pred_df = pd.DataFrame(pred_output)
pred_df.to_csv(f'{RESULT_DIR}/prediction_on_test.csv', index=False)

# === Save summary table ===
summary_df = pd.DataFrame(summary_rows)
summary_df.sort_values(by='F1 Score (test)', ascending=False, inplace=True)
print('\n===== TEST METRICS SUMMARY =====')
print(summary_df)
summary_df.to_csv(f'{RESULT_DIR}/model_performance_summary.csv', index=False)

with open(f'{RESULT_DIR}/best_thresholds.json', 'w') as f:
    json.dump(threshold_dict, f, indent=2)

# === Additional reporting: feature importance & PR curve for best model ===
def plot_top_features(feature_scores, title, outfile, top_k=12):
    df_imp = pd.DataFrame({'feature': feature_scores.index, 'importance': feature_scores.values})
    df_imp = df_imp.sort_values('importance', ascending=False).head(top_k)
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=df_imp, x='importance', y='feature', color='steelblue')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=250)
    plt.close()

# Global feature importance (Random Forest)
rf_model = trained_models.get('Random Forest')
if rf_model is not None and hasattr(rf_model, 'feature_importances_'):
    fi = pd.Series(rf_model.feature_importances_, index=feature_cols)
    fi.sort_values(ascending=False).to_csv(f'{RESULT_DIR}/feature_importance_random_forest.csv', header=['importance'])
    plot_top_features(fi, 'Random Forest - Feature Importance', f'{RESULT_DIR}/feature_importance_random_forest.png')

# Global feature weights (Logistic Regression, absolute coefficients)
lr_model = trained_models.get('Logistic Regression')
if lr_model is not None and hasattr(lr_model, 'coef_'):
    coef = pd.Series(np.abs(lr_model.coef_[0]), index=feature_cols)
    coef.sort_values(ascending=False).to_csv(f'{RESULT_DIR}/feature_weights_logistic.csv', header=['abs_coefficient'])
    plot_top_features(coef, 'Logistic Regression - |Coefficient|', f'{RESULT_DIR}/feature_weights_logistic.png')

# Precision-Recall curve for best-F1 model
if not summary_df.empty:
    best_model_name = summary_df.iloc[0]['Model']
    best_prob = pred_output.get(f'{best_model_name}_prob')
    if best_prob is not None:
        prec, rec, _ = precision_recall_curve(y_test, best_prob)
        pr_auc = np.trapz(rec, prec)
        plt.figure(figsize=(6, 5))
        plt.plot(rec, prec, label=f'{best_model_name} (AUPR≈{pr_auc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {best_model_name}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'{RESULT_DIR}/pr_curve_best_model.png', dpi=250)
        plt.close()
        with open(f'{RESULT_DIR}/pr_auc_best_model.json', 'w') as f:
            json.dump({'best_model': best_model_name, 'pr_auc': float(pr_auc)}, f, indent=2)

print('\nTraining complete. Artifacts saved under Result/.')
