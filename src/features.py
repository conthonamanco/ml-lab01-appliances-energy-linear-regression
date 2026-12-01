"""Tạo đặc trưng – mọi phép biến đổi ở đây đều được biện minh trong notebooks/01_eda.ipynb."""
import numpy as np
import pandas as pd

from .config import (TARGET, LOG_TARGET, INDOOR, OUTDOOR, IN_T, IN_RH,
                     DYN_DIFFS, DYN_STD_WINDOW, TARGET_LAGS)


def add_time_features(df):
    """Thêm đặc trưng thời gian: giờ, thứ, cuối tuần, sin/cos giờ, one-hot giờ (h_1..h_23)."""
    df = df.copy()
    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek          # 0 = Thứ Hai
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)
    dummies = pd.get_dummies(df["hour"], prefix="h").astype(int)
    for h in range(1, 24):
        df[f"h_{h}"] = dummies.get(f"h_{h}", 0)
    return df


def add_target_transform(df):
    """Thêm log(Appliances). Appliances >= 10 Wh nên dùng log trực tiếp được."""
    df = df.copy()
    df[LOG_TARGET] = np.log(df[TARGET])
    return df


def add_group_features(df):
    """Đặc trưng tóm tắt theo nhóm (một cách giảm đa cộng tuyến)."""
    df = df.copy()
    df["T_in_mean"] = df[IN_T].mean(axis=1)
    df["RH_in_mean"] = df[IN_RH].mean(axis=1)
    df["T_in_minus_out"] = df["T_in_mean"] - df["T_out"]
    df["lights_on"] = (df["lights"] > 0).astype(int)
    return df


def add_sensor_dynamics(df, cols=None, diffs=DYN_DIFFS, std_window=DYN_STD_WINDOW):
    """Biến động gần đây của cảm biến (chỉ dùng quá khứ, không rò rỉ thông tin):
    - {c}_d{k}: thay đổi so với k bước trước (1 bước = 10 phút)
    - {c}_std{w}: độ lệch chuẩn trong w bước gần nhất
    Vài dòng đầu chuỗi chưa đủ lịch sử được điền 0 (coi như không thay đổi).
    Dữ liệu phải được sắp xếp theo thời gian và tính TRƯỚC khi chia train/test."""
    df = df.sort_values("date").copy()
    cols = cols or (INDOOR + OUTDOOR)
    new = {}
    for c in cols:
        for k in diffs:
            new[f"{c}_d{k}"] = df[c].diff(k)
        new[f"{c}_std{std_window}"] = df[c].rolling(std_window).std()
    return pd.concat([df, pd.DataFrame(new, index=df.index).fillna(0.0)], axis=1)


def add_target_lags(df, lags=TARGET_LAGS):
    """Giá trị quá khứ của log(Appliances) – CHỈ dùng cho biến thể 'dự báo 10 phút tới'.
    Các dòng đầu không đủ lịch sử mang NaN, cần loại bỏ trước khi huấn luyện."""
    df = df.sort_values("date").copy()
    for k in lags:
        df[f"lag{k}"] = df[LOG_TARGET].shift(k)
    df["roll6"] = df[LOG_TARGET].shift(1).rolling(6).mean()
    return df


def build_features(df):
    """Toàn bộ pipeline đặc trưng dùng chung; bỏ rv2 vì trùng hoàn toàn rv1."""
    df = add_time_features(df)
    df = add_target_transform(df)
    df = add_group_features(df)
    df = add_sensor_dynamics(df)
    return df.drop(columns=["rv2"], errors="ignore").reset_index(drop=True)
