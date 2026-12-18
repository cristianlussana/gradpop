"""ERA5 production catalog: CDS datasets, variables, levels, times, tasks.

Exactly as used for the archive (Nov-Dec 2026). The NetCDF short names are
the names cfgrib gives (t2m, mx2t, fg10, ...); they name the archive folders.
"""
from __future__ import annotations

from dataclasses import dataclass

FIRST_YEAR = 1940

DATASETS = {
    "sfc": "reanalysis-era5-single-levels",
    "plev": "reanalysis-era5-pressure-levels",
    "const": "reanalysis-era5-single-levels",
}

# (CDS name, NetCDF short name, type)
# type: inst = value at the time stamp; accum = accumulated over the previous
# hour; max / min = over the previous hour (all end-labelled, as in ERA5).
SFC = [
    ("2m_temperature", "t2m", "inst"),
    ("maximum_2m_temperature_since_previous_post_processing", "mx2t", "max"),
    ("minimum_2m_temperature_since_previous_post_processing", "mn2t", "min"),
    ("2m_dewpoint_temperature", "d2m", "inst"),
    ("total_precipitation", "tp", "accum"),
    ("snowfall", "sf", "accum"),
    ("large_scale_precipitation", "lsp", "accum"),
    ("convective_precipitation", "cp", "accum"),
    ("snow_depth", "sd", "inst"),
    ("snow_density", "rsn", "inst"),
    ("mean_sea_level_pressure", "msl", "inst"),
    ("surface_pressure", "sp", "inst"),
    ("10m_u_component_of_wind", "u10", "inst"),
    ("10m_v_component_of_wind", "v10", "inst"),
    ("10m_wind_gust_since_previous_post_processing", "fg10", "max"),
    ("total_cloud_cover", "tcc", "inst"),
    ("surface_solar_radiation_downwards", "ssrd", "accum"),
    ("surface_thermal_radiation_downwards", "strd", "accum"),
    # CDS renamed "evaporation" -> "total_evaporation" on 15 Dec 2026 (data unchanged)
    ("total_evaporation", "e", "accum"),
    ("runoff", "ro", "accum"),
    ("total_column_water_vapour", "tcwv", "inst"),
]

PLEV = [
    ("geopotential", "z", "inst"),
    ("temperature", "t", "inst"),
    ("specific_humidity", "q", "inst"),
    ("u_component_of_wind", "u", "inst"),
    ("v_component_of_wind", "v", "inst"),
    ("vertical_velocity", "w", "inst"),
    ("fraction_of_cloud_cover", "cc", "inst"),
]
PLEV_LEVELS = ["300", "500", "700", "850", "900", "925", "950", "1000"]

CONST = [
    ("geopotential", "z", "const"),
    ("land_sea_mask", "lsm", "const"),
]

VARIABLES = {"sfc": SFC, "plev": PLEV, "const": CONST}

TIMES = {
    "sfc": [f"{h:02d}:00" for h in range(24)],
    "plev": ["00:00", "06:00", "12:00", "18:00"],
    "const": ["00:00"],
}

# ERA5T (preliminary) is about 5 days behind real time: a month is requested
# only when it ended at least this many days ago.
ERA5T_LAG_DAYS = 6

# SGE tasks (sge/run_era5.sh): 3-year blocks from 1940;
# tasks 1..NBLOCKS = sfc, NBLOCKS+1..2*NBLOCKS = plev.
BLOCK_YEARS = 3
NBLOCKS = 29            # 1940 + 29*3 = 2027 > last year needed


@dataclass(frozen=True)
class Task:
    kind: str
    first_year: int
    last_year: int


def cds_names(kind: str):
    return [c for c, _, _ in VARIABLES[kind]]


def short_names(kind: str):
    return [s for _, s, _ in VARIABLES[kind]]


def task(n: int) -> Task:
    """SGE task number -> kind and years (same mapping as the archive run)."""
    if not 1 <= n <= 2 * NBLOCKS:
        raise ValueError(f"task must be 1..{2 * NBLOCKS}, got {n}")
    kind = "sfc" if n <= NBLOCKS else "plev"
    b = (n - 1) % NBLOCKS
    y1 = FIRST_YEAR + BLOCK_YEARS * b
    return Task(kind, y1, y1 + BLOCK_YEARS - 1)


def task_of(kind: str, year: int) -> int:
    """Inverse of task(): the SGE task that holds `year` of `kind`."""
    if kind not in ("sfc", "plev"):
        raise ValueError(kind)
    b = (year - FIRST_YEAR) // BLOCK_YEARS
    if not 0 <= b < NBLOCKS:
        raise ValueError(f"year {year} outside the task range")
    return b + 1 + (NBLOCKS if kind == "plev" else 0)
