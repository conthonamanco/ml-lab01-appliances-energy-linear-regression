"""Đánh giá mô hình thống nhất cho cả nhóm, để các mô hình so sánh được với nhau."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_report(y_true_wh, y_pred_wh, y_true_log=None, y_pred_log=None, name="model"):
    """Chỉ số trên thang Wh (MAE, RMSE, R²) và R² trên thang log nếu có."""
    out = {
        "model": name,
        "MAE (Wh)": mean_absolute_error(y_true_wh, y_pred_wh),
        "RMSE (Wh)": mean_squared_error(y_true_wh, y_pred_wh) ** 0.5,
        "R2 (Wh)": r2_score(y_true_wh, y_pred_wh),
    }
    if y_true_log is not None and y_pred_log is not None:
        out["R2 (log)"] = r2_score(y_true_log, y_pred_log)
    return out


def to_wh(pred, log_target=True):
    """Đưa dự đoán về Wh. Mô hình học trên log(y) thì lấy exp."""
    return np.exp(pred) if log_target else np.asarray(pred)


def constant_baseline(train_y_wh, test_y_wh):
    """Mốc so sánh: luôn dự đoán trung vị của train."""
    pred = np.full(len(test_y_wh), np.median(train_y_wh))
    return regression_report(test_y_wh, pred, name="Baseline: trung vị train")


def results_table(rows):
    return pd.DataFrame(rows).set_index("model").round(3)
