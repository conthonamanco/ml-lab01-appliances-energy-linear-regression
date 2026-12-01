# Dữ liệu

- **Nguồn:** UCI Machine Learning Repository – *Appliances energy prediction* (id 374)
  https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
- **Giấy phép:** CC BY 4.0 (được phép lưu lại và chia sẻ, cần trích dẫn nguồn).
- **Trích dẫn:** Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). *Data driven prediction models of energy use of appliances in a low-energy house.* Energy and Buildings, 140, 81–97.

| Thư mục | Nội dung |
|---|---|
| `raw/energydata_complete.csv` | File gốc, 19.735 dòng × 29 cột, ~12 MB. **Không sửa file này.** |
| `processed/` | Dữ liệu đã thêm đặc trưng, sinh ra khi chạy `notebooks/01_eda.ipynb` (không đưa lên git). |

Nếu `raw/` bị thiếu, `src/data.py` sẽ tự tải lại (thử UCI trước, sau đó bản sao GitHub của tác giả:
https://github.com/LuisM78/Appliances-energy-prediction-data).
