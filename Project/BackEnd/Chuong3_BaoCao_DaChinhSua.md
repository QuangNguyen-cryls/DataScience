# Chương 3: Phân tích và tiền xử lý dữ liệu

## Giới thiệu về bộ dữ liệu

- Dữ liệu được lấy từ Kaggle thông qua nghiên cứu **Framingham Heart Study**
- Link: https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression
- Bộ dữ liệu gốc có **4,238 dòng** và **16 cột** (15 features + 1 label)

## 3.1. Các feature của dữ liệu

### 3.1.1. Thông tin tổng quan

- **Tổng số dòng**: 4,238 dòng
- **Tổng số cột**: 16 cột (15 features + 1 label)
- **Số lượng features**: 15 đặc trưng

### 3.1.2. Danh sách các features

**Các feature trong bộ dữ liệu:**

1. **male**: Giới tính của bệnh nhân (0 = nữ, 1 = nam)
2. **age**: Tuổi của bệnh nhân
3. **education**: Trình độ học vấn
4. **currentsmoker**: Bệnh nhân có hút thuốc hiện tại hay không (0 = không, 1 = có)
5. **cigsperday**: Số lượng điếu thuốc hút mỗi ngày
6. **bpmeds**: Bệnh nhân đã từng uống thuốc cao huyết áp hay không (0 = không, 1 = có)
7. **prevalentstroke**: Bệnh nhân đã từng bị đột quỵ trước đây hay không (0 = không, 1 = có)
8. **prevalenthyp**: Bệnh nhân đã từng bị cao huyết áp hay không (0 = không, 1 = có)
9. **diabetes**: Bệnh nhân có từng bị tiểu đường trước đây hay không (0 = không, 1 = có)
10. **totchol**: Mức độ cholesterol tổng (mg/dL)
11. **sysbp**: Huyết áp tâm thu (mmHg)
12. **diabp**: Huyết áp tâm trương (mmHg)
13. **bmi**: Chỉ số khối cơ thể (cân nặng / (chiều cao)²)
14. **heartrate**: Nhịp tim trên phút (bpm)
15. **glucose**: Chỉ số đường huyết (mg/dL)

**Label cần dự đoán:**
- **tenyearchd**: Label dự đoán có bị bệnh tim trong 10 năm tới hay không (0 = không, 1 = có)

## 3.2. Phân chia dữ liệu

### 3.2.1. Tỷ lệ phân chia

Nhóm chia dữ liệu thành 3 phần với tỷ lệ như sau:

- **Test**: 10% (dữ liệu cuối cùng để đánh giá mô hình)
- **Train**: ~70% (dữ liệu để huấn luyện mô hình)
- **Validate**: ~20% (dữ liệu để kiểm thử và tối ưu mô hình)

**Lưu ý:** Tỷ lệ chính xác là:
1. Chia tổng thể: Test = 10%, Train + Valid = 90%
2. Từ 90% còn lại, chia: Valid = 20%/90% ≈ 22.2% của phần train+valid, tương đương ~20% tổng số
3. Train = phần còn lại, tương đương ~70% tổng số

### 3.2.2. Mục đích của từng tập dữ liệu

- **Tập train**: Dùng để huấn luyện các mô hình Machine Learning
- **Tập validate**: Dùng để:
  - Kiểm thử mô hình trong quá trình phát triển
  - Tối ưu ngưỡng phân loại (threshold tuning)
  - Đánh giá hiệu suất trước khi test cuối cùng
- **Tập test**: Dùng để đánh giá chất lượng cuối cùng của mô hình với dữ liệu chưa từng thấy (unseen data)

**Quan trọng:** Việc phân chia được thực hiện với `stratify` để đảm bảo tỷ lệ lớp (class distribution) được giữ nguyên trong cả 3 tập, tránh sự mất cân bằng không mong muốn.

## 3.3. Làm sạch dữ liệu

### 3.3.1. Loại bỏ dữ liệu trùng lặp

- Sử dụng hàm `drop_duplicates()` để loại bỏ các bản ghi trùng lặp hoàn toàn
- Chỉ áp dụng cho 70% dữ liệu được chọn để làm sạch (30% còn lại giữ nguyên để test)

### 3.3.2. Loại bỏ giá trị không hợp lệ

Nhóm thực hiện kiểm tra và loại bỏ các giá trị ngoài ngưỡng sinh lý hợp lý:

**Tuổi (age):**
- Loại bỏ: Tuổi < 0 hoặc > 120

**Huyết áp (sysbp, diabp):**
- Loại bỏ: Huyết áp < 0 hoặc > 300 mmHg

**Cholesterol (totchol):**
- Loại bỏ: Cholesterol < 0 mg/dL

**BMI:**
- Loại bỏ: BMI < 0 hoặc > 100

**Nhịp tim (heartrate):**
- Loại bỏ: Nhịp tim < 30 hoặc > 220 bpm

**Glucose:**
- Loại bỏ: Glucose < 50 hoặc > 600 mg/dL

**Số lượng thuốc lá (cigsperday):**
- Loại bỏ: Giá trị < 0

**Lưu ý:** Các giá trị không hợp lệ được thay thế bằng NaN (không phải xóa dòng) để xử lý ở bước tiếp theo, tránh mất mát dữ liệu không cần thiết.

## 3.4. Xử lý giá trị thiếu (Missing Values)

### 3.4.1. Phương pháp xử lý hai bước

Nhóm sử dụng phương pháp **hai bước** để xử lý giá trị thiếu một cách chính xác:

**Bước 1: KNN Imputer (ước lượng ban đầu)**
- Sử dụng `KNNImputer` với `n_neighbors=5` để điền tạm các giá trị thiếu
- Phương pháp này sử dụng giá trị trung bình của k hàng xóm gần nhất để ước lượng
- Mục đích: Tạo dữ liệu ban đầu đầy đủ để có thể huấn luyện mô hình ở bước tiếp theo

**Bước 2: Random Forest Regressor (dự đoán chính xác)**
- Với mỗi cột có giá trị thiếu, nhóm:
  1. Tách dữ liệu thành hai phần: có giá trị và không có giá trị
  2. Sử dụng các cột khác làm features để huấn luyện `RandomForestRegressor`
  3. Dự đoán giá trị thiếu cho từng cột một cách riêng biệt
  4. Thay thế giá trị từ KNN Imputer bằng giá trị dự đoán từ Random Forest

**Ưu điểm của phương pháp này:**
- **Chính xác hơn**: Random Forest có thể học được mối quan hệ phức tạp giữa các features
- **Giảm ảnh hưởng sai lệch**: Sử dụng thông tin từ tất cả các features liên quan
- **Phù hợp với từng cột**: Mỗi cột được xử lý riêng với mô hình phù hợp

### 3.4.2. Xử lý trong quá trình huấn luyện

Sau khi đã xử lý missing values ở bước tiền xử lý, trong quá trình huấn luyện mô hình (`ModelTrain.py`), nhóm sử dụng **SimpleImputer với strategy='median'** để:

- Xử lý các giá trị thiếu còn sót lại (nếu có)
- Đảm bảo tính nhất quán: Imputer được fit chỉ trên tập train và áp dụng cho validation và test
- Tránh hiện tượng **data leakage** (rò rỉ dữ liệu)

**Lưu ý quan trọng:** Việc fit imputer chỉ trên tập train là một nguyên tắc quan trọng trong Machine Learning để đảm bảo mô hình được đánh giá công bằng trên dữ liệu mới.

## 3.5. Trực quan hóa dữ liệu

### 3.5.1. Phân tích phân phối các feature

Nhóm thực hiện các biểu đồ để phân tích phân phối của từng feature:

- **Histogram**: Để quan sát phân phối giá trị của các feature liên tục
- **Box plot**: Để phát hiện outliers và hiểu rõ hơn về phân phối
- **Bar chart**: Để phân tích các feature phân loại (categorical)

### 3.5.2. Phân tích mối quan hệ giữa feature và label

**Scatter plots:**
- Tạo scatter plots cho các feature quan trọng nhất so với label `tenyearchd`
- Sử dụng màu sắc và kích thước điểm để phân biệt giữa các lớp (có bệnh/không bệnh)
- Thêm trend line để quan sát xu hướng mối quan hệ

**Ma trận tương quan (Correlation Matrix):**
- Tính toán và hiển thị ma trận tương quan giữa tất cả các features và label
- Xác định các features có tương quan mạnh với nguy cơ mắc bệnh tim

### 3.5.3. Phân tích độ quan trọng của features

Nhóm sử dụng nhiều phương pháp để đánh giá độ quan trọng của từng feature:

**1. Correlation với target:**
- Tính hệ số tương quan Pearson giữa mỗi feature và label
- Sắp xếp theo giá trị tuyệt đối của correlation

**2. Feature Importance từ Random Forest:**
- Huấn luyện Random Forest và lấy `feature_importances_`
- Đo mức độ đóng góp của mỗi feature trong việc giảm entropy/impurity

**3. Feature Importance từ Logistic Regression:**
- Sử dụng giá trị tuyệt đối của hệ số (`|coefficient|`) làm thước đo
- Đo mức độ ảnh hưởng của feature đến xác suất dự đoán

**4. Điểm tổng hợp:**
- Kết hợp 3 phương pháp trên để có đánh giá toàn diện
- Xác định top features có ảnh hưởng lớn nhất đến nguy cơ mắc bệnh tim

### 3.5.4. Kết quả trực quan hóa

Các biểu đồ và phân tích được lưu thành file:
- `feature_scatter_plots.png`: Scatter plots cho top features
- `detailed_scatter_plots.png`: Scatter plots chi tiết cho top 4 features
- `feature_importance_comparison.png`: So sánh feature importance từ các phương pháp khác nhau
- `feature_importance_analysis.csv`: Bảng tổng hợp kết quả phân tích

**Mục đích:**
- Hiểu rõ đặc điểm của dữ liệu
- Xác định các yếu tố nguy cơ chính
- Hỗ trợ quyết định trong việc lựa chọn và xử lý features
- Cung cấp cơ sở cho việc giải thích kết quả dự đoán sau này

---

**Tóm tắt quy trình tiền xử lý:**
1. Đọc dữ liệu gốc (4,238 dòng, 16 cột)
2. Làm sạch dữ liệu: Loại bỏ trùng lặp và giá trị không hợp lệ
3. Xử lý missing values: KNN Imputer + Random Forest Regressor
4. Phân chia dữ liệu: Train (~70%), Valid (~20%), Test (10%)
5. Trực quan hóa và phân tích: Scatter plots, correlation, feature importance
6. Sẵn sàng cho quá trình huấn luyện mô hình


