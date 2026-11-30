"""Study sites. Each site is a 20 km x 20 km box on the native 10 m grid of one Sentinel-2 tile."""

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rasterio.transform import from_origin

DATA_ROOT = Path(os.environ.get("CHM_DATA", "data"))

RES = 10  # m, Sentinel-2 input grid
SIZE = 20_000  # m, side of the box
TARGET_RES = (10, 5, 2.5)  # LiDAR target resolutions written by prepare_lidar.py
MAX_DATES = 12  # Sentinel-2 dates kept per site
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S2_NODATA = -10000
S1_NODATA = -32768
VEG_MIN_HEIGHT = 1.5  # m
CROP_MAX_HEIGHT = 5.0  # m, inside crop parcels lower targets are set to 0


@dataclass(frozen=True)
class Site:
    name: str
    crs: str
    xmin: int
    ymin: int
    year: int  # LiDAR HD flight year; S1 and S2 are taken from the same year
    doy_lidar: int  # day of year of the LiDAR flight (area-weighted dominant date over the box)
    s2_tile: str

    @property
    def xmax(self):
        return self.xmin + SIZE

    @property
    def ymax(self):
        return self.ymin + SIZE

    @property
    def bounds(self):
        return self.xmin, self.ymin, self.xmax, self.ymax

    @property
    def H(self):
        return SIZE // RES

    @property
    def W(self):
        return SIZE // RES

    @property
    def dir(self):
        return DATA_ROOT / self.name

    @property
    def s2_period(self):
        return f"{self.year}-05-01", f"{self.year}-10-31"

    @property
    def rpg_layer(self):
        return f"RPG.{self.year}:parcelles_graphiques"

    def transform(self, res=RES):
        return from_origin(self.xmin, self.ymax, res, res)

    def shape(self, res=RES):
        n = int(round(SIZE / res))
        return n, n


SITES = {
    # Landes de Gascogne, maritime-pine plantations. LiDAR HD flown 24 Aug - 9 Sep 2023 (dominant date 6 Sep).
    "landes": Site("landes", "EPSG:32630", 665700, 4895600, 2023, 249, "30TXQ"),
    # Forêt de Bouconne near Toulouse, oak forest in a farmland mosaic. LiDAR HD flown 29 May - 1 Jun 2022.
    "bouconne": Site("bouconne", "EPSG:32631", 347680, 4825060, 2022, 150, "31TCJ"),
    # Vosges around Gérardmer, mountain forest, mainly conifers. LiDAR HD flown 7 Mar - 21 Apr 2022 (dominant 21 Apr).
    "gerardmer": Site("gerardmer", "EPSG:32632", 336160, 5315440, 2022, 111, "32ULU"),
}


def get(name):
    if name not in SITES:
        raise SystemExit(f"unknown site {name!r}; known: {', '.join(SITES)}")
    return SITES[name]


def doy(d):
    """Day of year of 'YYYY-MM-DD' or 'YYYYMMDD'."""
    d = d.replace("-", "")[:8]
    return date(int(d[:4]), int(d[4:6]), int(d[6:8])).timetuple().tm_yday
