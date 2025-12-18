import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

"""
InferPatient.py
---------------
Script nhập thông số bệnh nhân và dự đoán nguy cơ bệnh tim với 3 mô hình Recall cao:
- HistGradientBoosting
- KNN (k=15)
- Decision Tree

Yêu cầu: đã chạy ModelTrain.py để sinh model & scaler & thresholds.
"""

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'DataSet'
MODEL_DIR = BASE_DIR / 'Model'
RESULT_DIR = BASE_DIR / 'Result'

# Tên mô hình dùng trong file saved và thresholds
MODELS = [
    ('HistGradientBoosting', 'hgb_model.pkl', False, None),   # (name, file, use_scaled, scaler_key)
    ('KNN (k=15)', 'knn_model.pkl', True, 'scaler_orig'),
    ('Decision Tree', 'dt_model.pkl', False, None)
]

# === Load artifacts ===
train_df = pd.read_csv(DATA_DIR / 'framingham_train.csv')
feature_cols = [c for c in train_df.columns if c != 'tenyearchd']

imputer = joblib.load(MODEL_DIR / 'imputer.pkl')
scaler_orig = joblib.load(MODEL_DIR / 'scaler_orig.pkl')

thresholds_path = RESULT_DIR / 'best_thresholds.json'
with open(thresholds_path, 'r') as f:
    threshold_dict = json.load(f)

# Load models
loaded_models = {}
for name, fname, _, _ in MODELS:
    path = MODEL_DIR / fname
    if path.exists():
        loaded_models[name] = joblib.load(path)
    else:
        print(f"[WARN] Không tìm thấy model file: {fname}, bỏ qua {name}")


def preprocess_input(features: dict):
    """
    features: dict {feature_name: value}
    Trả về:
      - X_df: DataFrame sau impute, theo đúng order feature_cols
      - X_orig_std: chuẩn hóa theo scaler_orig (dùng cho KNN)
    """
    # đảm bảo đầy đủ cột, thiếu -> NaN
    row = {col: features.get(col, np.nan) for col in feature_cols}
    X = pd.DataFrame([row])
    X_imp = pd.DataFrame(imputer.transform(X), columns=feature_cols)
    X_orig_std = scaler_orig.transform(X_imp)
    return X_imp, X_orig_std


def predict_patient(features: dict):
    X_imp, X_orig_std = preprocess_input(features)
    results = {}
    for name, _, use_scaled, scaler_key in MODELS:
        model = loaded_models.get(name)
        if model is None:
            continue
        if use_scaled:
            if scaler_key == 'scaler_orig':
                X_used = X_orig_std
            else:
                X_used = X_imp.values
        else:
            X_used = X_imp.values

        if hasattr(model, 'predict_proba'):
            prob = model.predict_proba(X_used)[:, 1][0]
        else:
            prob = model.decision_function(X_used)[0]
            # đưa về [0,1] xấp xỉ bằng logistic
            prob = 1 / (1 + np.exp(-prob))

        thr = threshold_dict.get(name, 0.5)
        pred = int(prob >= thr)
        results[name] = {
            'probability': float(prob),
            'threshold': float(thr),
            'prediction': pred
        }
        # optional per-instance explanation (only if SHAP available and model tree-based)
        if HAS_SHAP and pred == 1 and name in ('HistGradientBoosting', 'Decision Tree'):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_used)
            arr = np.asarray(shap_vals)
            # Handle different shapes from SHAP outputs
            if arr.ndim == 3:  # (classes, samples, features) or (models, samples, features)
                # choose class 1 if binary
                arr = arr[1] if arr.shape[0] > 1 else arr[0]
            if arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr[0]
            # If transposed (features, 2) like (n_features, n_outputs), fix orientation
            if arr.ndim == 2 and arr.shape[0] == len(feature_cols) and arr.shape[1] != len(feature_cols):
                arr = arr[:, 0]
            if arr.ndim == 2 and arr.shape[1] == len(feature_cols):
                arr = arr[0]
            if arr.ndim != 1 or len(arr) != len(feature_cols):
                # fallback: skip explanation if shape unexpected
                results[name]['top_positive_features'] = {'note': 'SHAP shape unexpected'}
            else:
                contrib = pd.Series(arr, index=feature_cols)
                contrib_sorted = contrib.sort_values(ascending=False)
                top_pos = contrib_sorted.head(5)
                results[name]['top_positive_features'] = top_pos.to_dict()
    return results


def demo():
    # Ví dụ nhập tay: điền giá trị cho tất cả feature (nếu thiếu sẽ thành NaN và được impute)
    sample = {
        # ví dụ: 'age': 54, 'cigsPerDay': 10, ...
    }
    out = predict_patient(sample)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    # CLI đơn giản: nhập thủ công từng trường nếu muốn
    print("Nhập giá trị cho từng đặc trưng (Enter để bỏ qua/NaN):")
    user_vals = {}
    for col in feature_cols:
        val = input(f"{col}: ").strip()
        if val == "":
            continue
        try:
            user_vals[col] = float(val)
        except ValueError:
            user_vals[col] = val

    res = predict_patient(user_vals)
    print("\nKết quả dự đoán:")
    print(json.dumps(res, indent=2))

