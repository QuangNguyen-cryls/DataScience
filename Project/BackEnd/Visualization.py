import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Thiết lập style
plt.style.use('default')
sns.set_palette("husl")

def load_and_explore_data():
    """Tải và khám phá dữ liệu"""
    try:
        df = pd.read_csv('DataSet/framingham_filled.csv')
        print(f"✓ Đã tải {len(df)} bản ghi")
        print(f"✓ Tỷ lệ bệnh tim: {df['tenyearchd'].mean():.2%}")
        return df
    except:
        print("❌ Không tìm thấy file dữ liệu")
        return None

def plot_age_distribution(df):
    """Phân bố tuổi theo nhóm bệnh"""
    plt.figure(figsize=(10, 6))
    
    # Histogram theo nhóm
    plt.subplot(1, 2, 1)
    plt.hist([df[df['tenyearchd']==0]['age'], df[df['tenyearchd']==1]['age']], 
             bins=20, alpha=0.7, label=['Không bệnh', 'Có bệnh'])
    plt.xlabel('Tuổi')
    plt.ylabel('Số người')
    plt.title('Phân bố tuổi')
    plt.legend()
    
    # Box plot
    plt.subplot(1, 2, 2)
    sns.boxplot(data=df, x='tenyearchd', y='age')
    plt.xlabel('Bệnh tim (0: Không, 1: Có)')
    plt.ylabel('Tuổi')
    plt.title('So sánh tuổi')
    
    plt.tight_layout()
    plt.show()

def plot_risk_factors(df):
    """Các yếu tố nguy cơ"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Huyết áp tâm thu
    sns.boxplot(data=df, x='tenyearchd', y='sysbp', ax=axes[0,0])
    axes[0,0].set_title('Huyết áp tâm thu')
    
    # Cholesterol
    sns.boxplot(data=df, x='tenyearchd', y='totchol', ax=axes[0,1])
    axes[0,1].set_title('Cholesterol')
    
    # BMI
    sns.boxplot(data=df, x='tenyearchd', y='bmi', ax=axes[1,0])
    axes[1,0].set_title('Chỉ số BMI')
    
    # Glucose
    sns.boxplot(data=df, x='tenyearchd', y='glucose', ax=axes[1,1])
    axes[1,1].set_title('Đường huyết')
    
    plt.tight_layout()
    plt.show()

def plot_categorical_factors(df):
    """Yếu tố phân loại"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Giới tính
    pd.crosstab(df['male'], df['tenyearchd']).plot(kind='bar', ax=axes[0,0])
    axes[0,0].set_title('Giới tính vs Bệnh tim')
    axes[0,0].set_xlabel('Giới tính (0: Nữ, 1: Nam)')
    
    # Hút thuốc
    pd.crosstab(df['currentsmoker'], df['tenyearchd']).plot(kind='bar', ax=axes[0,1])
    axes[0,1].set_title('Hút thuốc vs Bệnh tim')
    axes[0,1].set_xlabel('Hút thuốc (0: Không, 1: Có)')
    
    # Tiểu đường
    pd.crosstab(df['diabetes'], df['tenyearchd']).plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('Tiểu đường vs Bệnh tim')
    axes[1,0].set_xlabel('Tiểu đường (0: Không, 1: Có)')
    
    # Tăng huyết áp
    pd.crosstab(df['prevalenthyp'], df['tenyearchd']).plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_title('Tăng huyết áp vs Bệnh tim')
    axes[1,1].set_xlabel('Tăng huyết áp (0: Không, 1: Có)')
    
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df):
    """Ma trận tương quan"""
    plt.figure(figsize=(12, 10))
    
    # Chọn các biến số
    numeric_cols = ['age', 'sysbp', 'diabp', 'totchol', 'bmi', 'heartrate', 'glucose', 'tenyearchd']
    corr_matrix = df[numeric_cols].corr()
    
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title('Ma trận tương quan các yếu tố')
    plt.tight_layout()
    plt.show()

def plot_risk_distribution(df):
    """Phân bố nguy cơ theo nhóm tuổi"""
    # Chia nhóm tuổi
    df['age_group'] = pd.cut(df['age'], bins=[30, 40, 50, 60, 70, 80], 
                            labels=['30-40', '40-50', '50-60', '60-70', '70-80'])
    
    plt.figure(figsize=(10, 6))
    
    # Tỷ lệ bệnh theo nhóm tuổi
    risk_by_age = df.groupby('age_group')['tenyearchd'].mean()
    risk_by_age.plot(kind='bar', color='coral')
    plt.title('Tỷ lệ bệnh tim theo nhóm tuổi')
    plt.xlabel('Nhóm tuổi')
    plt.ylabel('Tỷ lệ bệnh tim')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def main():
    """Chạy tất cả biểu đồ"""
    print("🔍 TRỰC QUAN HÓA DỮ LIỆU DỰ ĐOÁN BỆNH TIM")
    print("=" * 50)
    
    # Tải dữ liệu
    df = load_and_explore_data()
    if df is None:
        return
    
    print("\n📊 Tạo các biểu đồ...")
    
    # 1. Phân bố tuổi
    print("1. Phân bố tuổi theo nhóm bệnh")
    plot_age_distribution(df)
    
    # 2. Các yếu tố nguy cơ liên tục
    print("2. Các yếu tố nguy cơ chính")
    plot_risk_factors(df)
    
    # 3. Các yếu tố phân loại
    print("3. Các yếu tố phân loại")
    plot_categorical_factors(df)
    
    # 4. Ma trận tương quan
    print("4. Ma trận tương quan")
    plot_correlation_heatmap(df)
    
    # 5. Phân bố nguy cơ theo tuổi
    print("5. Nguy cơ theo nhóm tuổi")
    plot_risk_distribution(df)
    
    print("\n✅ Hoàn thành trực quan hóa!")

if __name__ == "__main__":
    main()
