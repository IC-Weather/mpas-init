"""Reuse only target geometry; every batch date must read fresh meteorology."""

from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

from netCDF4 import Dataset
import numpy as np
import pytest

from mpas_init.__main__ import main
from test_forecast_selection import expand_forecast
from initialization_fixture import case
from mpas_init.mesh import write_static
import mpas_init


def test_batch_reuses_geometry_and_matches_independent_dates(tmp_path, monkeypatch):
    import mpas_init.initialize as initialization
    source, static = case(tmp_path)
    write_static(tmp_path / 'static.nc', static)
    multi = expand_forecast(tmp_path / 'source.nc', tmp_path / 'multi.nc', members=(0,))
    epoch = source.valid_time
    dates = [epoch.isoformat(), (epoch + timedelta(hours=6)).isoformat()]
    common = ['mpas-init', '--levels', '3', '--source', str(multi),
              '--static', str(tmp_path / 'static.nc')]
    paths = [tmp_path / ('batch-' + str(i) + '.nc') for i in range(2)]
    reports = [tmp_path / ('report-' + str(i) + '.json') for i in range(2)]
    original, calls = initialization._geometry_fields, []
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(initialization, '_geometry_fields', counted)
    options = [item for date, path, report in zip(dates, paths, reports)
               for item in ('--valid', date, '--output', str(path), '--inventory', str(report))]
    monkeypatch.setattr(sys, 'argv', common + options)
    main()
    assert len(calls) == 1
    for date, path, report in zip(dates, paths, reports):
        assert json.loads(report.read_text())['valid_time'] == date
        separate = tmp_path / ('separate-' + path.name)
        monkeypatch.setattr(sys, 'argv', common + ['--valid', date, '--output', str(separate)])
        main()
        assert separate.read_bytes() == path.read_bytes()
    assert len(calls) == 3
    with Dataset(paths[0]) as a, Dataset(paths[1]) as b:
        assert not np.array_equal(a['u'][:], b['u'][:]), 'batch reused old meteorology'
        assert a['zgrid'][:].tobytes() == b['zgrid'][:].tobytes()


def test_constants_option_changes_only_the_thermodynamic_state_and_is_recorded(tmp_path, monkeypatch):
    _, static = case(tmp_path)
    write_static(tmp_path / 'static.nc', static)
    outputs = {}
    for name, options in (('default', []), ('mpas', ['--constants', 'mpas']), ('ufs', ['--constants', 'ufs'])):
        outputs[name] = tmp_path / (name + '.nc')
        monkeypatch.setattr(sys, 'argv', ['mpas-init', '--levels', '3', '--source', str(tmp_path / 'source.nc'), '--static',
                                          str(tmp_path / 'static.nc'), '--output', str(outputs[name]), *options])
        main()
    assert outputs['default'].read_bytes() == outputs['mpas'].read_bytes()
    with Dataset(outputs['mpas']) as a, Dataset(outputs['ufs']) as b:
        assert 'mpas_init_constants' not in a.ncattrs() and b.mpas_init_constants == 'ufs'
        changed = {name for name in a.variables if a[name][:].tobytes() != b[name][:].tobytes()}
        assert {'rho', 'theta', 'rho_base', 'theta_base', 'surface_pressure'} <= changed
        assert changed <= {'rho', 'theta', 'rho_base', 'theta_base', 'surface_pressure', 'precipw', 'w'}


@pytest.mark.parametrize('defect', ('count', 'duplicate', 'existing_second', 'inventory_count', 'inventory_alias'))
def test_batch_preflight_finishes_before_imports_or_first_output(tmp_path, defect):
    first, second = tmp_path / 'first.nc', tmp_path / 'second.nc'
    paths = [first, second]
    if defect == 'duplicate':
        paths[1] = first
    if defect == 'existing_second':
        second.write_bytes(b'preserve')
    options = ['--valid', '2024-05-21T00:00:00Z', '--output', str(paths[0]),
               '--valid', '2024-05-21T06:00:00Z', '--output', str(paths[1])]
    if defect == 'count':
        options = options[:-2]
    if defect.startswith('inventory'):
        options += ['--inventory', str(tmp_path / 'report.json')]
        if defect == 'inventory_alias':
            options += ['--inventory', str(first)]
    result = subprocess.run([sys.executable, '-S', '-B', '-m', 'mpas_init', '--source', 'absent.nc',
                             '--static', 'absent.nc', *options], cwd=tmp_path,
                            env={**os.environ, 'PYTHONPATH': str(Path(mpas_init.__file__).resolve().parent.parent)},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and 'error:' in result.stderr
    assert 'ModuleNotFoundError' not in result.stderr
    assert not first.exists()
    if defect == 'existing_second':
        assert second.read_bytes() == b'preserve'
