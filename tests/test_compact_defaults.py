"""Read-only CLI constants must not change ordinary writable API ownership."""

import numpy as np
import pytest
import torch
from netCDF4 import Dataset

from mpas_init._cold_start import cold_start_zeros
from mpas_init.output import _write_tensor
from mpas_init.initialize import initialize_dycore
from initialization_fixture import case


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_compact_dycore_constants_keep_values_and_default_ownership(tmp_path, dtype):
    source, static = case(tmp_path, dtype)
    dense = initialize_dycore(source, static, n_levels=3)
    compact = initialize_dycore(source, static, n_levels=3, compact_defaults=True)
    for name in dense:
        assert torch.equal(dense[name], compact[name]), name
    names = ('qc', 'qr', 'qi', 'qs', 'qg', 'dss', 't_init')
    for name in names:
        assert compact[name].untyped_storage().nbytes() == torch.empty((), dtype=dtype).element_size()
    dense['qc'][0, 0] = 7
    assert dense['qc'][0, 1] == 0
    assert all(torch.count_nonzero(dense[name]) == 0 for name in names[1:])
    owned = compact['qc'].clone()
    owned[0, 0] = 7
    assert torch.count_nonzero(compact['qc']) == 0 and owned[0, 1] == 0


@pytest.mark.parametrize('record', (False, True))
@pytest.mark.parametrize('expanded', (False, True))
def test_tensor_writer_bounds_each_host_copy_and_preserves_layout(tmp_path, record, expanded):
    value = (cold_start_zeros(torch.zeros((), dtype=torch.float64), (31, 7), compact=True) if expanded
             else torch.arange(217, dtype=torch.float64).reshape(7, 31).T)
    blocks = []
    with Dataset(tmp_path / 'bounded.nc', 'w') as ds:
        ds.createDimension('n', 31)
        ds.createDimension('level', 7)
        if record:
            ds.createDimension('Time', None)
        variable = ds.createVariable('v', 'f8', (('Time',) if record else ()) + ('n', 'level'))
        class Observed:
            dtype = variable.dtype
            def __setitem__(self, key, array):
                blocks.append(array.nbytes)
                assert array.flags.c_contiguous
                variable[key] = array
        _write_tensor(Observed(), value, record=record, max_bytes=7 * 8 * 3)
        np.testing.assert_array_equal(variable[0] if record else variable[:], value.numpy())
    assert len(blocks) == 11 and max(blocks) <= 7 * 8 * 3


def test_native_compact_defaults_preserve_independent_dense_api():
    from mpas_init.profiles import initialize_native_noah, NATIVE_STATIC_DIMENSIONS, NATIVE_ZERO_DIMENSIONS
    sizes = dict(nCells=3, nMonths=12, nlcat=20, nscat=16)
    statics = {name: torch.full(tuple(sizes[d] for d in dims), .3, dtype=torch.float64)
               for name, dims in NATIVE_STATIC_DIMENSIONS.items()}
    dycore = {name: torch.zeros(3, 5, dtype=torch.float64) for name in ('rho', 'qc', 'qr', 'qi', 'qs', 'qg')}
    dense = initialize_native_noah(statics, dycore, 'MODIFIED_IGBP_MODIS_NOAH')
    compact = initialize_native_noah(statics, dycore, 'MODIFIED_IGBP_MODIS_NOAH', compact_defaults=True)
    for name in NATIVE_ZERO_DIMENSIONS:
        assert torch.equal(dense[name], compact[name])
        assert compact[name].untyped_storage().nbytes() == 8
    dense['ni'][0, 0] = 1
    assert dense['ni'][0, 1] == 0 and torch.count_nonzero(dense['nr']) == 0


def test_tracer_compact_defaults_preserve_independent_dense_api():
    from mpas_init.tracers import initialize_ufs_tracers
    from test_tracers import generated_inputs

    source, atmosphere, fields = generated_inputs()
    dense = initialize_ufs_tracers(source, atmosphere, fields)
    compact = initialize_ufs_tracers(source, atmosphere, fields, compact_defaults=True)
    for name in dense:
        assert torch.equal(dense[name], compact[name]), name
    for name in ('ni', 'nr'):
        assert compact[name].untyped_storage().nbytes() == fields['rho'].element_size()
    dense['ni'][0, 0] = 1
    assert dense['ni'][0, 1] == 0 and torch.count_nonzero(dense['nr']) == 0
