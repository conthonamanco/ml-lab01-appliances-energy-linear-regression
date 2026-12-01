# Dự đoán điện năng tiêu thụ của thiết bị gia dụng bằng Linear Regression

Lab 01 – Machine Learning: dự đoán `Appliances` (Wh trong 10 phút) từ nhiệt độ và độ ẩm trong các phòng, thời tiết bên ngoài và các đặc trưng thời gian.

**Câu hỏi thảo luận**
1. Những yếu tố môi trường nào có quan hệ mạnh nhất với điện năng tiêu thụ?
2. Dữ liệu cảm biến trong nhiều phòng có giúp dự đoán tốt hơn so với chỉ dùng thời tiết bên ngoài không?

**Dữ liệu:** [UCI – Appliances energy prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), 19.735 quan sát (10 phút/lần, 11/01–27/05/2016). Xem chi tiết trong [`data/README.md`](data/README.md).

## Cấu trúc thư mục

```
.
├── data/
│   ├── raw/energydata_complete.csv   # dữ liệu gốc (~12 MB, có sẵn trong repo)
│   └── processed/                    # sinh ra khi chạy notebook, không đưa lên git
├── notebooks/
│   ├── 01_eda.ipynb                  # EDA đầy đủ (15 mục), đã chạy sẵn kết quả
│   └── models/
│       ├── 00_model_template.ipynb   # mẫu notebook cho mô hình của từng thành viên
│       └── README.md                 # bảng phân công mô hình
├── src/                              # code dùng chung cho cả nhóm
│   ├── config.py                     # đường dẫn, nhóm biến, tập biến rút gọn theo VIF
│   ├── data.py                       # đọc/tự tải dữ liệu
│   ├── features.py                   # đặc trưng thời gian, log(y), biến trung bình nhóm
│   ├── split.py                      # chia train/test theo thời gian, TimeSeriesSplit
│   └── evaluate.py                   # MAE/RMSE/R² trên thang Wh, mốc so sánh
├── reports/
│   ├── 01_eda_report.html            # bản HTML của EDA để xem không cần Python
│   ├── figures/                      # hình PNG để chèn vào báo cáo
│   └── results/                      # mỗi mô hình lưu một file kết quả .csv
├── app/                              # ứng dụng dự đoán (làm sau)
├── requirements.txt
└── README.md
```

## Cách chạy

### Trên máy cá nhân
```bash
git clone https://github.com/<github-user>/<ten-repo>.git
cd <ten-repo>
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook          # hoặc mở thư mục bằng VS Code
```
Mở `notebooks/01_eda.ipynb` rồi chọn Run All.

### Trên Google Colab
1. Mở https://colab.research.google.com → **GitHub** → dán link repo → chọn notebook.
2. Bỏ comment ô "Chỉ dùng trên Google Colab" ở đầu notebook (sửa URL repo), chạy ô đó rồi Run All.

Dữ liệu chỉ ~12 MB và Linear Regression huấn luyện trong vài giây, nên máy cá nhân hay Colab đều đủ; không cần GPU hay Kaggle.

## Quy ước chung khi làm mô hình (rút ra từ EDA)
- Chia **theo thời gian** (`src.split.time_split`: 75% đầu train, 25% cuối test), không chia ngẫu nhiên.
- Ưu tiên mục tiêu `log_y = log(Appliances)`, nhưng luôn báo cáo MAE/RMSE trên **thang Wh** và so với mốc dự đoán hằng số.
- Mã hóa giờ bằng one-hot (`HOUR_DUMMIES`) hoặc sin/cos, không dùng giờ dạng số.
- Bỏ `rv2` (trùng `rv1`); không dùng giá trị trễ của `Appliances`.
- Đa cộng tuyến mạnh: muốn diễn giải hệ số thì dùng tập biến rút gọn (`VIF_REDUCED`), biến trung bình nhóm hoặc Ridge.

## Tài liệu tham khảo
- Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). *Data driven prediction models of energy use of appliances in a low-energy house.* Energy and Buildings, 140, 81–97.
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
