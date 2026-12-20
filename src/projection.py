import numpy as np
from pyproj import Transformer

TO_LAMBERT93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)

def to_xyt(wkt: str, speed: float) -> np.ndarray:
    inner = wkt[wkt.index("(") + 1 : wkt.rindex(")")]
    lon_lat_t = np.array(inner.replace(",", " ").split(), dtype=np.float64).reshape(-1, 3)
    return lon_lat_t_to_xyt(lon_lat_t, speed)

def lon_lat_t_to_xyt(lon_lat_t: np.ndarray, speed: float) -> np.ndarray:
    lon, lat, t = np.asarray(lon_lat_t, dtype=np.float64).transpose()
    x, y = TO_LAMBERT93.transform(lon, lat)
    return np.column_stack([x, y, speed * (t - t[0])])