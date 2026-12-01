"""Tạo đặc trưng – mọi phép biến đổi ở đây đều được biện minh trong notebooks/01_eda.ipynb."""
import numpy as np
import pandas as pd

from .config import TARGET, LOG_TARGET, INDOOR, IN_T, IN_RH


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


def build_features(df):
    """Toàn bộ pipeline đặc trưng dùng chung; bỏ rv2 vì trùng hoàn toàn rv1."""
    df = add_time_features(df)
    df = add_target_transform(df)
    df = add_group_features(df)
    return df.drop(columns=["rv2"], errors="ignore")
