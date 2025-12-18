import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def predict_missing_values(df):
    """
    Hàm dự đoán các giá trị bị thiếu (NA) trong dataset.
    Bước 1: dùng KNN Imputer để xử lý tạm thời các NA cơ bản.
    Bước 2: với mỗi cột có NA, huấn luyện mô hình RandomForest để dự đoán lại chính xác hơn.
    """

    # Tạo bản sao để không thay đổi gốc
    df_copy = df.copy()

    # Thay NA text thành NaN thật (phòng khi CSV ghi 'NA' thay vì NaN)
    df_copy = df_copy.replace('NA', np.nan)

    # Bước 1: điền tạm giá trị bằng KNN Imputer (để mô hình có dữ liệu ban đầu)
    knn = KNNImputer(n_neighbors=5)
    df_imputed = pd.DataFrame(knn.fit_transform(df_copy), columns=df_copy.columns)

    # Bước 2: dùng mô hình học máy để dự đoán lại chính xác hơn cho từng cột bị thiếu
    for col in df_copy.columns:
        if df_copy[col].isna().sum() > 0:
            print(f'Dự đoán giá trị thiếu cho cột: {col}')

            # Tách dữ liệu có và không có giá trị ở cột này
            df_known = df_copy[df_copy[col].notna()]
            df_unknown = df_copy[df_copy[col].isna()]

            X_train = df_known.drop(columns=[col])
            y_train = df_known[col]
            X_pred = df_unknown.drop(columns=[col])

            # Dự đoán nếu có dữ liệu đủ
            if len(df_unknown) > 0 and len(X_train) > 0:
                # Xử lý NaN trong X_train và X_pred trước khi huấn luyện
                from sklearn.impute import SimpleImputer
                
                # Điền NaN trong X_train bằng median
                imputer = SimpleImputer(strategy='median')
                X_train_imputed = imputer.fit_transform(X_train)
                X_pred_imputed = imputer.transform(X_pred)
                
                model = RandomForestRegressor(random_state=42)
                model.fit(X_train_imputed, y_train)
                df_imputed.loc[df_copy[col].isna(), col] = model.predict(X_pred_imputed)

    return df_imputed

# --- Chạy thử ---
df = pd.read_csv('DataSet/framingham_cleaned.csv')   # Đọc file đã làm sạch từ Normalize.py
df_filled = predict_missing_values(df)

print("Số giá trị NA ban đầu:", df.isna().sum().sum())
print("Số giá trị NA sau khi dự đoán:", df_filled.isna().sum().sum())

# Lưu kết quả ra file mới
df_filled.to_csv('framingham_filled.csv', index=False)
