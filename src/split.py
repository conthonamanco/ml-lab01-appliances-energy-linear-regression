"""Chia dữ liệu theo thời gian (EDA mục 11: KHÔNG chia ngẫu nhiên vì tự tương quan cao)."""
from sklearn.model_selection import TimeSeriesSplit

from .config import TRAIN_FRAC


def time_split(df, train_frac=TRAIN_FRAC):
    """train = train_frac dữ liệu đầu theo thời gian, test = phần còn lại."""
    df = df.sort_values("date")
    cut = df["date"].quantile(train_frac)
    return df[df["date"] <= cut].copy(), df[df["date"] > cut].copy()


def time_cv(n_splits=5):
    """Cross-validation theo thời gian, dùng trên tập train."""
    return TimeSeriesSplit(n_splits=n_splits)
