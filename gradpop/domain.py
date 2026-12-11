"""Target domains and how to cut them out of a source grid.

Rule (see README): same box for every dataset, snapped to the source's own
grid (points on or inside the edges), no interpolation at download time.
Latitude is stored north -> south, longitude -180..180 increasing
(for 0..360 sources: 330..359.x and 0..65 concatenated, 330.. relabelled -30..).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Tolerance (degrees) for "on the edge"; source grids store float32 coords.
EPS = 1e-4


@dataclass(frozen=True)
class Box:
    name: str
    north: float
    south: float
    west: float   # -180..180
    east: float   # -180..180, east > west (box must not cross 180°)

    @property
    def cds_area(self):
        """CDS 'area' order: [N, W, S, E]."""
        return [self.north, self.west, self.south, self.east]


# Europe / MEPS + buffer (see docs/bigeu_domain.md)
BIGEU = Box("bigeu", north=85.0, south=30.0, west=-30.0, east=65.0)


def lon_to_180(lon):
    """Map longitudes to [-180, 180)."""
    lon = np.asarray(lon, dtype=np.float64)
    return ((lon + 180.0) % 360.0) - 180.0


def lat_indices(lat, box: Box = BIGEU):
    """Indices of source latitudes inside the box, ordered north -> south.

    Works for ascending or descending sources and for Gaussian latitudes.
    """
    lat = np.asarray(lat, dtype=np.float64)
    inside = np.where((lat <= box.north + EPS) & (lat >= box.south - EPS))[0]
    if inside.size == 0:
        raise ValueError(f"no latitudes of the source inside {box.name}")
    return inside[np.argsort(-lat[inside], kind="stable")]


def lon_indices(lon, box: Box = BIGEU):
    """Indices of source longitudes inside the box and their new values.

    Returns (idx, lon_new): idx indexes the source longitude axis, lon_new is
    in -180..180 and increasing. For a 0..360 source this is 330..359.x
    followed by 0..65, with 330.. relabelled to -30..
    """
    lon180 = lon_to_180(lon)
    inside = np.where((lon180 >= box.west - EPS) & (lon180 <= box.east + EPS))[0]
    if inside.size == 0:
        raise ValueError(f"no longitudes of the source inside {box.name}")
    order = np.argsort(lon180[inside], kind="stable")
    idx = inside[order]
    return idx, lon180[idx]


def lon_pieces(idx):
    """Split sorted-by-new-longitude indices into contiguous source slices.

    For a 0..360 source and the bigeu box this gives two slices
    (330..359 and 0..65); used to read with plain slices over OPeNDAP.
    Returns a list of (start, stop) with stop exclusive, in output order.
    """
    idx = np.asarray(idx)
    pieces = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i != prev + 1:
            pieces.append((start, prev + 1))
            start = i
        prev = i
    pieces.append((start, prev + 1))
    return pieces


def ncss_boxes(box: Box = BIGEU, source_lon_0_360: bool = True):
    """Lon/lat boxes for a THREDDS NetCDF Subset Service request.

    Returns a list of dicts (north/south/west/east). For 0..360 sources the
    box crossing 0°E is given both as one request (west<0) and, as a
    fallback, two requests; callers choose. Here: the two-piece version.
    """
    if not source_lon_0_360 or box.west >= 0:
        return [dict(north=box.north, south=box.south, west=box.west, east=box.east)]
    return [
        dict(north=box.north, south=box.south, west=box.west + 360.0, east=359.999),
        dict(north=box.north, south=box.south, west=0.0, east=box.east),
    ]


def expected_shape(box: Box, dlat: float, dlon: float):
    """Number of points (lat, lon) of a regular grid aligned with the edges."""
    nlat = int(round((box.north - box.south) / dlat)) + 1
    nlon = int(round((box.east - box.west) / dlon)) + 1
    return nlat, nlon
