import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def clean_framingham_data(file_path='../DataSet/framingham.csv', clean_ratio=0.7):
    """
    Hàm làm sạch dữ liệu Framingham - chỉ làm sạch 70% dữ liệu
    30% còn lại giữ nguyên để test
    """
    
    print("=" * 50)
    print("    LÀM SẠCH 70% DỮ LIỆU FRAMINGHAM")
    print("=" * 50)
    
    # 1. ĐỌC DỮ LIỆU
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Đọc file thành công: {df.shape}")
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file {file_path}")
        return None, None
    
    original_count = len(df)
    
    # 2. CHIA DỮ LIỆU: 70% để làm sạch, 30% giữ nguyên
    df_clean, df_test = train_test_split(df, test_size=0.3, random_state=42)
    
    print(f"📊 Chia dữ liệu:")
    print(f"   - 70% để làm sạch: {len(df_clean)} dòng")
    print(f"   - 30% giữ nguyên: {len(df_test)} dòng")
    
    # 3. XÓA TRÙNG LẶP (chỉ trong phần 70%)
    original_clean_count = len(df_clean)
    duplicates = df_clean.duplicated().sum()
    if duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"🧹 Xóa {duplicates} dòng trùng lặp")
    else:
        print("✅ Không có dòng trùng lặp")
    
    # 4. KIỂM TRA MISSING VALUES (chỉ trong phần 70%)
    missing_data = df_clean.isnull().sum()
    if missing_data.sum() > 0:
        print(f"\n📊 GIÁ TRỊ THIẾU (trong 70% dữ liệu):")
        for col, missing in missing_data[missing_data > 0].items():
            percent = (missing / len(df_clean)) * 100
            print(f"   - {col}: {missing} ({percent:.1f}%)")
        print("💡 Cần xử lý missing values trước khi train model")
    else:
        print("✅ Không có giá trị thiếu")
    
    # 5. KIỂM TRA DỮ LIỆU KHÔNG HỢP LỆ (chỉ trong phần 70%)
    print(f"\n KIỂM TRA DỮ LIỆU KHÔNG HỢP LỆ:")
    
    invalid_count = 0
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        # Tuổi: 0-120
        if 'age' in col.lower():
            invalid = ((df_clean[col] < 0) | (df_clean[col] > 120)).sum()
            if invalid > 0:
                df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 120)]
                print(f"   - {col}: Xóa {invalid} giá trị tuổi không hợp lệ")
                invalid_count += invalid
        
        # Huyết áp: 0-300
        elif any(x in col.lower() for x in ['bp', 'pressure', 'systolic', 'diastolic']):
            invalid = ((df_clean[col] < 0) | (df_clean[col] > 300)).sum()
            if invalid > 0:
                df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 300)]
                print(f"   - {col}: Xóa {invalid} giá trị huyết áp không hợp lệ")
                invalid_count += invalid
        
        # Cholesterol: >= 0
        elif 'chol' in col.lower():
            invalid = (df_clean[col] < 0).sum()
            if invalid > 0:
                df_clean = df_clean[df_clean[col] >= 0]
                print(f"   - {col}: Xóa {invalid} giá trị cholesterol âm")
                invalid_count += invalid
        
        # BMI: 0-100
        elif 'bmi' in col.lower():
            invalid = ((df_clean[col] < 0) | (df_clean[col] > 100)).sum()
            if invalid > 0:
                df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 100)]
                print(f"   - {col}: Xóa {invalid} giá trị BMI không hợp lệ")
                invalid_count += invalid
        
        # Heart rate/pulse: 30-220
        elif any(x in col.lower() for x in ['heart', 'rate', 'pulse']):
            invalid = ((df_clean[col] < 30) | (df_clean[col] > 220)).sum()
            if invalid > 0:
                df_clean = df_clean[(df_clean[col] >= 30) & (df_clean[col] <= 220)]
                print(f"   - {col}: Xóa {invalid} giá trị nhịp tim không hợp lệ")
                invalid_count += invalid
        
        # Glucose: 50-600
        elif 'glucose' in col.lower():
            invalid_low = (df_clean[col] < 50).sum()
            invalid_high = (df_clean[col] > 600).sum()
            invalid = invalid_low + invalid_high
            if invalid > 0:
                if invalid_low > 0:
                    print(f"   - {col}: {invalid_low} giá trị < 50 mg/dL")
                if invalid_high > 0:
                    print(f"   - {col}: {invalid_high} giá trị > 600 mg/dL")
                df_clean = df_clean[(df_clean[col] >= 50) & (df_clean[col] <= 600)]
                print(f"   - {col}: Tổng xóa {invalid} giá trị glucose không hợp lệ")
                invalid_count += invalid
        
        # Cigarettes per day: >= 0
        elif any(x in col.lower() for x in ['cigar', 'smoke']):
            invalid = (df_clean[col] < 0).sum()
            if invalid > 0:
                df_clean = df_clean[df_clean[col] >= 0]
                print(f"   - {col}: Xóa {invalid} giá trị thuốc lá âm")
                invalid_count += invalid
    
    if invalid_count == 0:
        print("✅ Không có dữ liệu không hợp lệ")
    
    # 6. CHUẨN HÓA TÊN CỘT
    df_clean.columns = df_clean.columns.str.strip().str.lower().str.replace(' ', '_')
    df_test.columns = df_test.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # 7. TỔNG KẾT
    print(f"\n" + "=" * 50)
    print("             TỔNG KẾT")
    print("=" * 50)
    print(f"Dữ liệu ban đầu: {original_count} dòng")
    print(f"70% sau làm sạch: {len(df_clean)} dòng")
    print(f"30% giữ nguyên: {len(df_test)} dòng")
    cleaned_removed = original_clean_count - len(df_clean)
    print(f"Đã xóa từ 70%: {cleaned_removed} dòng")
    print(f"✅ Dữ liệu sẵn sàng cho train/test!")
    
    return df_clean, df_test

def save_cleaned_data(df_clean, df_test, clean_path='framingham_cleaned.csv', test_path='framingham_test.csv'):
    """Lưu dữ liệu đã làm sạch và dữ liệu test"""
    success = True
    if df_clean is not None:
        df_clean.to_csv(clean_path, index=False)
        print(f" Đã lưu dữ liệu cleaned: {clean_path}")
    else:
        success = False
    
    if df_test is not None:
        df_test.to_csv(test_path, index=False)
        print(f"Đã lưu dữ liệu test: {test_path}")
    else:
        success = False
        
    return success

# CHẠY HÀM
if __name__ == "__main__":
    df_clean, df_test = clean_framingham_data('DataSet/framingham.csv')
    
    if df_clean is not None and df_test is not None:
        save_cleaned_data(df_clean, df_test)
