"""葵花圆盘内的 0.05° 离线海陆掩膜，仅按中心所在格判定。"""
from pathlib import Path
import zlib

import numpy as np

_mask = None


def is_land(lat, lon) -> bool:
    global _mask
    if lat is None or lon is None or not np.isfinite(lat) or not np.isfinite(lon):
        return False
    lon = lon % 360.0
    if not (-60.0 <= lat < 60.0 and 80.0 <= lon < 200.0):
        return False
    if _mask is None:
        raw = Path(__file__).with_name("landmask.zlib").read_bytes()
        rows = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(2400, 300).copy()
        np.bitwise_xor.accumulate(rows, axis=0, out=rows)
        _mask = np.unpackbits(rows, axis=1)
    r = min(2399, int((60.0 - lat) / 0.05))
    c = min(2399, int((lon - 80.0) / 0.05))
    return bool(_mask[r, c])
