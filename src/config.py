"""Đường dẫn và nhóm biến dùng chung cho toàn bộ dự án (đúc kết từ notebooks/01_eda.ipynb)."""
from pathlib import Path

# Thư mục gốc của repo (thư mục chứa src/)
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "energydata_complete.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
MIRROR_CSV_URL = "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv"

RANDOM_STATE = 42

# ---- Biến mục tiêu ----
TARGET = "Appliances"        # Wh trong 10 phút
LOG_TARGET = "log_y"         # log(Appliances) – EDA khuyến nghị dùng làm mục tiêu

# ---- Nhóm biến đầu vào ----
IN_T = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]                       # nhiệt độ 8 phòng
IN_RH = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]      # độ ẩm 8 phòng
INDOOR = IN_T + IN_RH
OUT_SENS = ["T6", "RH_6"]                                                     # cảm biến gắn ngoài nhà
WEATHER = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]  # trạm thời tiết
OUTDOOR = OUT_SENS + WEATHER
RANDOM = ["rv1", "rv2"]                                                       # rv2 trùng rv1 -> bỏ rv2
ENERGY = ["lights"]

# Đặc trưng thời gian do src.features.add_time_features tạo ra
HOUR_DUMMIES = [f"h_{h}" for h in range(1, 24)]                               # one-hot giờ (bỏ h_0 làm mốc)
TIME_CYCLIC = ["sin_hour", "cos_hour"]
TIME_BASIC = ["is_weekend"]

# Tập biến còn lại sau khi loại dần VIF > 10 (mục 9 của EDA) – dùng cho mô hình dễ diễn giải
VIF_REDUCED = ["lights", "T3", "T4", "T5", "T8", "RH_1", "RH_2", "RH_3", "RH_5", "RH_7", "RH_8",
               "RH_9", "RH_6", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]

# Tỉ lệ dữ liệu đầu (theo thời gian) dùng để huấn luyện
TRAIN_FRAC = 0.75

# ---- Biến động cảm biến (src.features.add_sensor_dynamics) ----
DYN_DIFFS = (1, 3, 6)        # thay đổi so với 10, 30, 60 phút trước
DYN_STD_WINDOW = 6           # độ lệch chuẩn trong 1 giờ gần nhất
def dyn_names(cols, diffs=DYN_DIFFS, std_window=DYN_STD_WINDOW):
    return [f"{c}_d{k}" for c in cols for k in diffs] + [f"{c}_std{std_window}" for c in cols]
DYN_INDOOR = dyn_names(INDOOR)
DYN_OUTDOOR = dyn_names(OUTDOOR)

# ---- Giá trị quá khứ của mục tiêu (chỉ cho biến thể dự báo 10 phút tới) ----
TARGET_LAGS = (1, 2, 3, 6, 144)   # 10, 20, 30, 60 phút trước và cùng giờ hôm qua
LAG_FEATURES = [f"lag{k}" for k in TARGET_LAGS] + ["roll6"]
