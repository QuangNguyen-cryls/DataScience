import pandas as pd
import numpy as np

df = pd.read_csv("BackEnd/DataSet/framingham.csv")

print(df.shape)
print(df.dtypes)

# Thiếu dữ liệu
print(df.isna().sum().sort_values(ascending=False))

# Trùng lặp
print("duplicates:", df.duplicated().sum())

# Phân phối nhãn
print(df["TenYearCHD"].value_counts(dropna=False), df["TenYearCHD"].mean())

# Quy tắc logic
mask_smoke = (df["currentSmoker"]==0) & (df["cigsPerDay"]>0)
print("vi phạm smoker rule:", mask_smoke.sum())

mask_bp = df["diaBP"] >= df["sysBP"]
print("vi phạm diaBP<sysBP:", mask_bp.sum())

# Khoảng giá trị (đếm ngoại lệ)
def out_of_range(col, lo, hi):
    m = (df[col] < lo) | (df[col] > hi)
    return col, m.sum()
checks = [
    ("age", 20, 90), ("sysBP", 80, 240), ("diaBP", 40, 140),
    ("BMI", 10, 60), ("heartRate", 40, 220), ("totChol", 100, 600),
    ("glucose", 40, 400), ("cigsPerDay", 0, np.inf),
]
for c, lo, hi in checks:
    print(out_of_range(c, lo, hi))

print(df.describe(percentiles=[.01,.05,.5,.95,.99]).T)