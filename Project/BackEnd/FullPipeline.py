import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import os


DATA_PATH_TEST = 'DataSet/framingham_test.csv'   # chỉnh về file test bất kỳ
MODEL_DIR = 'Model'
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
LR_PATH = os.path.join(MODEL_DIR, 'lr_model.pkl')
RF_PATH = os.path.join(MODEL_DIR, 'rf_model.pkl')

## 1. LOAD VÀ LÀM SẠCH FILE TEST (Loại các giá trị thật bất hợp lý, điền NaN)
def clean_and_impute(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # Clean: Loại các giá trị ngoài khoảng hợp lý (tuỳ biến)
    for col in numeric_cols:
        if 'age' in col:
            df.loc[(df[col] < 0) | (df[col] > 120), col] = np.nan
        elif 'bp' in col:
            df.loc[(df[col] < 0) | (df[col] > 300), col] = np.nan
        elif 'chol' in col:
            df.loc[df[col] < 0, col] = np.nan
        elif 'bmi' in col:
            df.loc[(df[col] < 0) | (df[col] > 100), col] = np.nan
        elif 'heart' in col:
            df.loc[(df[col] < 30) | (df[col] > 220), col] = np.nan
        elif 'glucose' in col:
            df.loc[(df[col] < 40) | (df[col] > 600), col] = np.nan
        elif 'cig' in col or 'smoke' in col:
            df.loc[df[col] < 0, col] = np.nan
    # Impute: dùng giá trị median cho số, mode cho categorical
    imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    return df

## 2. CHUẨN HOÁ Y NHƯ LÚC TRAIN
scaler = joblib.load(SCALER_PATH)

# 3. LOAD MODEL
lr_model = joblib.load(LR_PATH)
rf_model = joblib.load(RF_PATH)

# 4. ĐỌC & XỬ LÝ FILE TEST MỚI
print(f"\n==> ĐỌC FILE TEST: {DATA_PATH_TEST}")
test_df = pd.read_csv(DATA_PATH_TEST)
test_labels = test_df['tenyearchd'] if 'tenyearchd' in test_df.columns else None
X_test = test_df.drop(columns=['tenyearchd']) if 'tenyearchd' in test_df else test_df.copy()
print(f"Trước khi làm sạch, test còn {X_test.isna().sum().sum()} NA")
X_test = clean_and_impute(X_test)
print(f"Sau khi làm sạch, test còn {X_test.isna().sum().sum()} NA")

# 5. CHUẨN HOÁ
X_test_std = scaler.transform(X_test)

# 6. DỰ ĐOÁN
print("\n--- PREDICT: LOGISTIC REGRESSION ---")
y_pred_lr = lr_model.predict(X_test_std)
y_prob_lr = lr_model.predict_proba(X_test_std)[:,1]

print("\n--- PREDICT: RANDOM FOREST ---")
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

# 7. ĐÁNH GIÁ NẾU CÓ NHÃN
if test_labels is not None:
    print("\n==== ĐÁNH GIÁ LOGISTIC REGRESSION ====")
    print(classification_report(test_labels, y_pred_lr, digits=3))
    print('Confusion matrix:\n', confusion_matrix(test_labels, y_pred_lr))
    print('F1:', f1_score(test_labels, y_pred_lr))
    print('ROC-AUC:', roc_auc_score(test_labels, y_prob_lr))
    print("\n==== ĐÁNH GIÁ RANDOM FOREST ====")
    print(classification_report(test_labels, y_pred_rf, digits=3))
    print('Confusion matrix:\n', confusion_matrix(test_labels, y_pred_rf))
    print('F1:', f1_score(test_labels, y_pred_rf))
    print('ROC-AUC:', roc_auc_score(test_labels, y_prob_rf))

# 8. Lưu kết quả
out_df = pd.DataFrame(X_test)
out_df['logreg_pred'] = y_pred_lr
out_df['logreg_prob'] = y_prob_lr
out_df['rf_pred'] = y_pred_rf
out_df['rf_prob'] = y_prob_rf
if test_labels is not None:
    out_df['y_true'] = test_labels.reset_index(drop=True)
out_df.to_csv('Result/predict_on_new_test.csv',index=False)
print('\n✅ Đã lưu predict_on_new_test.csv với kết quả dự đoán!')
