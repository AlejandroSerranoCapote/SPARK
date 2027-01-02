import os
import struct
import numpy as np

from spark.data.dataset import SpectroscopyDataset
from spark.data.importer import read_ufs_file, load_data


def _write_synthetic_ufs(path, wl, td, data, wl_unit="nm", time_unit="ps"):
    def _pack_str(s):
        b = s.encode("utf-8")
        return struct.pack(">i", len(b)) + b

    def _pack_arr(a):
        a64 = np.asarray(a, dtype=">f8")
        return struct.pack(">i", len(a64)) + a64.tobytes()

    with open(path, "wb") as f:
        f.write(_pack_str("Version2"))
        f.write(_pack_str("Wavelength"))
        f.write(_pack_str(wl_unit))
        f.write(_pack_arr(wl))
        f.write(_pack_str("Time"))
        f.write(_pack_str(time_unit))
        f.write(_pack_arr(td))
        f.write(_pack_str("DA"))
        f.write(struct.pack(">i", 0))  # float64 flag
        f.write(struct.pack(">ii", data.shape[0], data.shape[1]))
        f.write(np.asarray(data, dtype=">f8").tobytes())
        f.write(_pack_str("Sample: synthetic_test"))


def test_dataset_operations():
    wl = np.linspace(400.0, 800.0, 40)
    td = np.linspace(-5.0, 50.0, 40)
    data = np.ones((40, 40)) * 2.0
    data[:, td > 0] += 5.0

    ds = SpectroscopyDataset(data, wl, td)
    ds.apply_baseline_correction(3)
    assert np.allclose(ds.data[:, 0], 0.0)

    ds.crop_wavelength(450.0, 700.0)
    assert ds.wl.min() >= 450.0 and ds.wl.max() <= 700.0

    ds.exclude_wavelength_ranges("500-550")
    assert not np.any((ds.wl >= 500.0) & (ds.wl <= 550.0))

    ds.normalize()
    assert np.isclose(np.max(np.abs(ds.data)), 1.0)


def test_ufs_binary_roundtrip(tmp_path):
    wl = np.linspace(420.0, 780.0, 32)
    td = np.linspace(-1.0, 100.0, 20)
    data = np.outer(np.sin(wl / 100.0), np.exp(-np.maximum(td, 0.0) / 20.0))

    ufs_file = tmp_path / "synthetic_test.ufs"
    _write_synthetic_ufs(str(ufs_file), wl, td, data, wl_unit="nm", time_unit="ps")

    d_out, wl_out, td_out, meta = read_ufs_file(str(ufs_file))
    assert d_out.shape == data.shape
    assert np.allclose(wl_out, wl)
    assert np.allclose(td_out, td)
    assert np.allclose(d_out, data)
    assert meta["wl_unit"] == "nm"
    assert meta["time_unit"] == "ps"

    d2, wl2, td2 = load_data(auto_path=str(ufs_file))
    assert np.allclose(d2, data)


def test_example_data_loads_cleanly():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    flups_csv = os.path.join(repo_root, "example_data", "FLUPS_csv", "flups_example.csv")
    tas_csv = os.path.join(repo_root, "example_data", "TAS_csv", "tas_sample.csv")
    if os.path.isfile(flups_csv):
        data, wl, td = load_data(auto_path=flups_csv)
        assert data.shape == (len(wl), len(td))
    if os.path.isfile(tas_csv):
        data, wl, td = load_data(auto_path=tas_csv)
        assert data.shape == (len(wl), len(td))
