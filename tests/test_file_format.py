"""Dense meshes must select large-variable storage without allocating the mesh."""

from netCDF4 import Dataset
import numpy as np
import pytest
import torch

from mpas_init._file_format import netcdf_format
from mpas_init._netcdf_schema import reserve_header


@pytest.mark.parametrize("storage", ("NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"))
def test_schema_does_not_copy_unwritten_arrays(tmp_path, storage):
    path = tmp_path / "header.nc"
    with Dataset(path, "w", format=storage) as ds:
        ds.set_fill_off()
        ds.createDimension("n", 500000)
        ds.createDimension("level", 8)
        ds.createVariable("anchor", "f8", ())
        reserve_header(ds)
        for index in range(20):
            variable = ds.createVariable("v" + str(index), "f8", ("n", "level"))
            variable.units = "unitless"
        ds.sync()
        # No array values exist yet. Moving them during header growth would
        # materialize hundreds of MB, despite disabled fill and deferred writes.
        assert path.stat().st_size < 1024**2


@pytest.mark.parametrize("cells,expected", [
    (10242, "NETCDF3_64BIT_OFFSET"),
    (1024002, "NETCDF3_64BIT_OFFSET"),
    (2621442, "NETCDF3_64BIT_DATA"),
    (5898242, "NETCDF3_64BIT_DATA"),
    (23592962, "NETCDF3_64BIT_DATA"),
    (65536002, "NETCDF3_64BIT_DATA"),
])
def test_dense_ic_storage(cells, expected):
    edges = 3 * cells - 6
    fields = {"zb": torch.empty((edges, 2, 56), device="meta", dtype=torch.float64)}
    assert netcdf_format(fields) == expected


def test_cdf2_variable_boundary():
    limit = (2**32 - 4) // 8
    assert netcdf_format({"v": torch.empty(limit, device="meta")}) == "NETCDF3_64BIT_OFFSET"
    assert netcdf_format({"v": torch.empty(limit + 1, device="meta")}) == "NETCDF3_64BIT_DATA"


def test_large_variable_actual_netcdf_roundtrip(tmp_path):
    # A sparse CDF-5 file tests real >4 GiB offsets without a >4 GiB fixture.
    path = tmp_path / "large.nc"
    length = 2**29 + 1
    fields = {"large": torch.empty(length, device="meta", dtype=torch.float64)}
    with Dataset(path, "w", format=netcdf_format(fields)) as ds:
        ds.set_fill_off()
        ds.createDimension("n", length)
        ds.createDimension("one", 1)
        anchor = ds.createVariable("anchor", "i4", ())
        reserve_header(ds)
        v = ds.createVariable("large", "f8", ("n",))
        after = ds.createVariable("after", "i4", ("one",))
        anchor[:] = 0
        v[0], v[-1] = 1.25, -2.5
        after[:] = [7]
    with Dataset(path) as ds:
        assert ds.data_model == "NETCDF3_64BIT_DATA"
        assert ds["large"].shape == (length,)
        np.testing.assert_array_equal([ds["large"][0], ds["large"][-1]], [1.25, -2.5])
        np.testing.assert_array_equal(ds["after"][:], [7])
    assert path.stat().st_size > 2**32
    assert path.stat().st_blocks * 512 < 2 * 1024**2
    path.unlink()


def test_both_writers_preserve_fields_in_large_file_format(tmp_path, monkeypatch):
    import mpas_init.mesh as mesh_io
    import mpas_init.output as output_io
    from mpas_init.initialize import initialize_dycore
    from initialization_fixture import case

    source, static = case(tmp_path)
    fields = initialize_dycore(source, static, n_levels=3)
    for writer, module in (("static", mesh_io), ("ic", output_io)):
        paths = []
        for storage in ("NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"):
            path = tmp_path / (writer + "-" + storage + ".nc")
            monkeypatch.setattr(module, "netcdf_format", lambda values, storage=storage: storage)
            if writer == "static":
                module.write_static(path, static)
            else:
                module.write_dycore(path, fields, static, source.valid_time)
            with Dataset(path) as ds:
                assert ds.data_model == storage
            paths.append(path)
        with Dataset(paths[0]) as a, Dataset(paths[1]) as b:
            for ds in (a, b):
                ds.set_auto_maskandscale(False)
                ds.set_auto_chartostring(False)
            assert a.variables.keys() == b.variables.keys()
            for name in a.variables:
                assert a[name].dtype == b[name].dtype
                assert a[name].dimensions == b[name].dimensions
                assert np.asarray(a[name][:]).tobytes() == np.asarray(b[name][:]).tobytes(), name
        # Exercise the actual prepared-static reader, not only netCDF4 directly.
        if writer == "static":
            loaded = mesh_io.read_static(paths[1])
            for name, value in static.fields.items():
                assert torch.equal(value, loaded.fields[name]), name


def test_ic_reserves_header_only_for_large_payloads(tmp_path, monkeypatch):
    import mpas_init.output as output_io
    from mpas_init.initialize import initialize_dycore
    from initialization_fixture import case

    source, static = case(tmp_path)
    fields = initialize_dycore(source, static, n_levels=3)
    calls = []
    original = output_io.reserve_header
    def observed(ds):
        calls.append(1)
        original(ds)
    monkeypatch.setattr(output_io, "reserve_header", observed)
    paths = []
    for threshold in (2**60, 0):
        monkeypatch.setattr(output_io, "_HEADER_RESERVE_THRESHOLD", threshold)
        path = tmp_path / (str(threshold) + ".nc")
        output_io.write_dycore(path, fields, static, source.valid_time)
        paths.append(path)
    assert len(calls) == 1
    assert paths[1].stat().st_size > paths[0].stat().st_size
    with Dataset(paths[0]) as a, Dataset(paths[1]) as b:
        for name in a.variables:
            assert np.asarray(a[name][:]).tobytes() == np.asarray(b[name][:]).tobytes(), name
