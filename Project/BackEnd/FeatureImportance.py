import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

def analyze_feature_importance(df_path='DataSet/framingham_filled.csv'):
    """
    Phân tích độ quan trọng của từng feature so với label TenYearCHD
    Sử dụng nhiều phương pháp: scatter plot, correlation, feature importance
    """
    
    print("=" * 60)
    print("    PHÂN TÍCH ĐỘ QUAN TRỌNG CỦA FEATURES")
    print("=" * 60)
    
    # 1. ĐỌC DỮ LIỆU
    try:
        df = pd.read_csv(df_path)
        print(f"✅ Đọc file thành công: {df.shape}")
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file {df_path}")
        return None
    
    # 2. CHUẨN BỊ DỮ LIỆU
    print(f"\n📊 Thông tin cơ bản:")
    print(f"   - Tổng số dòng: {len(df)}")
    print(f"   - Tổng số cột: {len(df.columns)}")
    print(f"   - Cột target: {df['tenyearchd'].value_counts().to_dict()}")
    print(f"   - Tỷ lệ mắc bệnh: {df['tenyearchd'].mean():.3f}")
    
    # Tách features và target
    feature_cols = [col for col in df.columns if col != 'tenyearchd']
    X = df[feature_cols]
    y = df['tenyearchd']
    
    print(f"   - Số features: {len(feature_cols)}")
    print(f"   - Features: {feature_cols}")
    
    # 3. PHÂN TÍCH CORRELATION
    print(f"\n🔍 PHÂN TÍCH CORRELATION:")
    correlations = df.corr()['tenyearchd'].drop('tenyearchd').sort_values(key=abs, ascending=False)
    
    print("Top 10 features có correlation mạnh nhất với TenYearCHD:")
    for i, (feature, corr) in enumerate(correlations.head(10).items(), 1):
        print(f"   {i:2d}. {feature:15s}: {corr:6.3f}")
    
    # 4. SCATTER PLOTS CHO TOP FEATURES
    print(f"\n📈 TẠO SCATTER PLOTS...")
    
    # Chọn top 6 features để vẽ scatter plot
    top_features = correlations.head(6).index.tolist()
    
    # Tạo figure với subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Scatter Plots: Top Features vs TenYearCHD', fontsize=16, fontweight='bold')
    
    for i, feature in enumerate(top_features):
        row = i // 3
        col = i % 3
        
        # Scatter plot với màu theo target
        scatter = axes[row, col].scatter(df[feature], df['tenyearchd'], 
                                        c=df['tenyearchd'], cmap='RdYlBu_r', 
                                        alpha=0.6, s=20)
        
        axes[row, col].set_xlabel(feature, fontsize=12)
        axes[row, col].set_ylabel('TenYearCHD', fontsize=12)
        axes[row, col].set_title(f'{feature}\nCorrelation: {correlations[feature]:.3f}', 
                                fontsize=11, fontweight='bold')
        
        # Thêm trend line
        z = np.polyfit(df[feature], df['tenyearchd'], 1)
        p = np.poly1d(z)
        axes[row, col].plot(df[feature], p(df[feature]), "r--", alpha=0.8, linewidth=2)
        
        # Format
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. FEATURE IMPORTANCE TỪ RANDOM FOREST
    print(f"\n🌲 FEATURE IMPORTANCE (Random Forest):")
    
    # Chuẩn hóa dữ liệu cho Random Forest
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Huấn luyện Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_scaled, y)
    
    # Lấy feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top 10 features quan trọng nhất:")
    for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']:15s}: {row['importance']:6.3f}")
    
    # 6. FEATURE IMPORTANCE TỪ LOGISTIC REGRESSION
    print(f"\n📊 FEATURE IMPORTANCE (Logistic Regression):")
    
    # Huấn luyện Logistic Regression
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_scaled, y)
    
    # Lấy coefficients (độ lớn)
    lr_importance = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': np.abs(lr.coef_[0])
    }).sort_values('coefficient', ascending=False)
    
    print("Top 10 features có coefficient lớn nhất:")
    for i, (_, row) in enumerate(lr_importance.head(10).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']:15s}: {row['coefficient']:6.3f}")
    
    # 7. TẠO BIỂU ĐỒ SO SÁNH FEATURE IMPORTANCE
    print(f"\n📊 TẠO BIỂU ĐỒ SO SÁNH...")
    
    # Chuẩn hóa importance scores về 0-1
    rf_norm = feature_importance['importance'] / feature_importance['importance'].max()
    lr_norm = lr_importance['coefficient'] / lr_importance['coefficient'].max()
    
    # Tạo DataFrame để so sánh
    comparison_df = pd.DataFrame({
        'feature': feature_cols,
        'rf_importance': rf_norm.values,
        'lr_importance': lr_norm.values,
        'correlation': np.abs(correlations[feature_cols]).values
    })
    
    # Chuẩn hóa correlation
    comparison_df['correlation'] = comparison_df['correlation'] / comparison_df['correlation'].max()
    
    # Vẽ biểu đồ so sánh
    fig, ax = plt.subplots(figsize=(15, 8))
    
    x = np.arange(len(feature_cols))
    width = 0.25
    
    ax.bar(x - width, comparison_df['rf_importance'], width, label='Random Forest', alpha=0.8)
    ax.bar(x, comparison_df['lr_importance'], width, label='Logistic Regression', alpha=0.8)
    ax.bar(x + width, comparison_df['correlation'], width, label='Correlation', alpha=0.8)
    
    ax.set_xlabel('Features', fontsize=12)
    ax.set_ylabel('Normalized Importance Score', fontsize=12)
    ax.set_title('So sánh Feature Importance từ các phương pháp khác nhau', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_cols, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 8. TỔNG KẾT
    print(f"\n" + "=" * 60)
    print("             TỔNG KẾT FEATURE IMPORTANCE")
    print("=" * 60)
    
    # Tính điểm tổng hợp (trung bình của 3 phương pháp)
    comparison_df['combined_score'] = (
        comparison_df['rf_importance'] + 
        comparison_df['lr_importance'] + 
        comparison_df['correlation']
    ) / 3
    
    top_features_combined = comparison_df.sort_values('combined_score', ascending=False)
    
    print("Top 10 features quan trọng nhất (điểm tổng hợp):")
    for i, (_, row) in enumerate(top_features_combined.head(10).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']:15s}: {row['combined_score']:6.3f}")
    
    # Lưu kết quả
    comparison_df.to_csv('feature_importance_analysis.csv', index=False)
    print(f"\n✅ Đã lưu kết quả phân tích vào: feature_importance_analysis.csv")
    print(f"✅ Đã lưu biểu đồ scatter plots: feature_scatter_plots.png")
    print(f"✅ Đã lưu biểu đồ so sánh: feature_importance_comparison.png")
    
    return comparison_df

def create_detailed_scatter_plots(df_path='DataSet/framingham_filled.csv'):
    """
    Tạo scatter plots chi tiết cho từng feature quan trọng
    """
    print(f"\n📈 TẠO SCATTER PLOTS CHI TIẾT...")
    
    df = pd.read_csv(df_path)
    
    # Chọn top 4 features quan trọng nhất
    correlations = df.corr()['tenyearchd'].drop('tenyearchd').sort_values(key=abs, ascending=False)
    top_4_features = correlations.head(4).index.tolist()
    
    # Tạo figure lớn hơn
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Scatter Plots Chi Tiết: Top 4 Features vs TenYearCHD', fontsize=16, fontweight='bold')
    
    for i, feature in enumerate(top_4_features):
        row = i // 2
        col = i % 2
        
        # Scatter plot với màu theo target và size theo target
        colors = ['red' if x == 1 else 'blue' for x in df['tenyearchd']]
        sizes = [30 if x == 1 else 10 for x in df['tenyearchd']]
        
        axes[row, col].scatter(df[feature], df['tenyearchd'], 
                              c=colors, s=sizes, alpha=0.6)
        
        axes[row, col].set_xlabel(feature, fontsize=12)
        axes[row, col].set_ylabel('TenYearCHD', fontsize=12)
        axes[row, col].set_title(f'{feature}\nCorrelation: {correlations[feature]:.3f}', 
                                fontsize=11, fontweight='bold')
        
        # Thêm trend line
        z = np.polyfit(df[feature], df['tenyearchd'], 1)
        p = np.poly1d(z)
        axes[row, col].plot(df[feature], p(df[feature]), "r--", alpha=0.8, linewidth=2)
        
        # Format
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].set_ylim(-0.1, 1.1)
    
    plt.tight_layout()
    plt.savefig('detailed_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Đã lưu scatter plots chi tiết: detailed_scatter_plots.png")

# CHẠY HÀM
if __name__ == "__main__":
    # Phân tích feature importance
    result_df = analyze_feature_importance()
    
    # Tạo scatter plots chi tiết
    create_detailed_scatter_plots()
    
    print(f"\n🎉 HOÀN THÀNH PHÂN TÍCH FEATURE IMPORTANCE!")
    print(f"📁 Các file đã tạo:")
    print(f"   - feature_importance_analysis.csv")
    print(f"   - feature_scatter_plots.png")
    print(f"   - feature_importance_comparison.png")
    print(f"   - detailed_scatter_plots.png")
