import numpy as np

from gradpop.domain import (BIGEU, expected_shape, lat_indices, lon_indices,
                            lon_pieces, lon_to_180, ncss_boxes)


def test_cds_area():
    assert BIGEU.cds_area == [85.0, -30.0, 30.0, 65.0]


def test_expected_shapes():
    assert expected_shape(BIGEU, 0.25, 0.25) == (221, 381)
    assert expected_shape(BIGEU, 0.5, 0.5) == (111, 191)
    assert expected_shape(BIGEU, 1.0, 1.0) == (56, 96)


def test_lat_descending_source():
    lat = np.arange(90, -90.5, -1.0)        # PSL 1°: 90 -> -90
    i = lat_indices(lat)
    assert i.size == 56
    assert lat[i][0] == 85 and lat[i][-1] == 30
    assert np.all(np.diff(lat[i]) < 0)


def test_lat_ascending_source_is_reordered():
    lat = np.arange(-90, 90.5, 0.25)
    i = lat_indices(lat)
    assert i.size == 221
    assert lat[i][0] == 85 and lat[i][-1] == 30


def test_lat_float32_edges_kept():
    lat = np.arange(90, -90.5, -1.0).astype(np.float32) + np.float32(1e-6)
    assert lat_indices(lat).size == 56


def test_lat_gaussian_points_inside_only():
    lat = np.linspace(89.463, -89.463, 256)  # ~0.703° spacing, not on the edges
    i = lat_indices(lat)
    assert lat[i].max() <= 85 and lat[i].min() >= 30
    assert np.all(np.diff(lat[i]) < 0)


def test_lon_0_360_source():
    lon = np.arange(0, 360, 1.0)
    idx, new = lon_indices(lon)
    assert idx.size == 96
    assert new[0] == -30 and new[-1] == 65
    assert np.allclose(np.diff(new), 1.0)
    assert idx[0] == 330 and idx[29] == 359 and idx[30] == 0 and idx[-1] == 65
    assert lon_pieces(idx) == [(330, 360), (0, 66)]


def test_lon_quarter_degree_0_360():
    lon = np.arange(0, 360, 0.25)
    idx, new = lon_indices(lon)
    assert idx.size == 381 and new[0] == -30 and new[-1] == 65


def test_lon_minus180_source_single_piece():
    lon = np.arange(-180, 180, 1.0)
    idx, new = lon_indices(lon)
    assert idx.size == 96 and new[0] == -30
    assert lon_pieces(idx) == [(150, 246)]


def test_lon_to_180():
    assert np.allclose(lon_to_180([0, 180, 330, 359.5, 360, -30]), [0, -180, -30, -0.5, 0, -30])


def test_ncss_boxes_split_at_zero():
    b = ncss_boxes(BIGEU, source_lon_0_360=True)
    assert len(b) == 2
    assert b[0]["west"] == 330 and b[1]["west"] == 0 and b[1]["east"] == 65
    assert len(ncss_boxes(BIGEU, source_lon_0_360=False)) == 1
