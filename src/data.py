"""Tải và đọc dữ liệu gốc."""
import io
import urllib.request
import zipfile

import pandas as pd

from .config import RAW_CSV, UCI_ZIP_URL, MIRROR_CSV_URL


def download_raw(path=RAW_CSV, force=False):
    """Tải energydata_complete.csv nếu chưa có: thử UCI trước, lỗi thì dùng bản sao GitHub của tác giả."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path
    try:
        raw = urllib.request.urlopen(UCI_ZIP_URL, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = [n for n in z.namelist() if n.endswith(".csv")][0]
            path.write_bytes(z.read(name))
        print("Đã tải dữ liệu từ UCI")
    except Exception as e:  # mạng chặn UCI, UCI bảo trì, ...
        print(f"Không tải được từ UCI ({e}) -> dùng bản sao GitHub")
        urllib.request.urlretrieve(MIRROR_CSV_URL, path)
    return path


def load_raw(path=RAW_CSV):
    """Đọc dữ liệu gốc (tự tải nếu thiếu), cột date ở dạng datetime, sắp xếp theo thời gian."""
    download_raw(path)
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)
