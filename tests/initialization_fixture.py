"""Generated tetrahedral inputs for allocation, batching and serialization tests."""

from dataclasses import replace

import torch

from mpas_init.mesh import GlobalStatic, MESH_FIELDS
from mpas_init.netcdf import read_atmosphere
from test_atmosphere import generated_source
from test_vertical_grid import tetrahedron


def case(tmp_path, dtype=torch.float64):
    path = tmp_path / 'source.nc'
    generated_source(path, '3d')
    source = read_atmosphere(path, include_relative_humidity=True)
    source = replace(source, fields={name: value.to(dtype) for name, value in source.fields.items()},
                     pressure=source.pressure.to(dtype), latitude=source.latitude.to(dtype),
                     longitude=source.longitude.to(dtype))
    mesh, radius = tetrahedron(dtype), 6371229.
    cells = torch.tensor([[1., 1., 1.], [-1., -1., 1.], [-1., 1., -1.], [1., -1., -1.]], dtype=dtype)
    cells = cells / torch.linalg.vector_norm(cells, dim=-1, keepdim=True) * radius
    edges = cells[mesh.cells_on_edge].sum(1)
    edges = edges / torch.linalg.vector_norm(edges, dim=-1, keepdim=True) * radius
    sizes = dict(nCells=4, nEdges=6, nVertices=4, maxEdges=3, maxEdges2=6, vertexDegree=3, TWO=2, FIFTEEN=15, R3=3)
    dimensions, values = {}, {}

    def add(name, dims, value):
        dimensions[name] = tuple(dims.split())
        values[name] = value if isinstance(value, torch.Tensor) else torch.full(
            tuple(sizes[d] for d in dimensions[name]), value, dtype=dtype)

    for location, points in (('Cell', cells), ('Edge', edges), ('Vertex', -cells)):
        dim = {'Cell': 'nCells', 'Edge': 'nEdges', 'Vertex': 'nVertices'}[location]
        for axis, coordinate in zip('xyz', points.unbind(-1)):
            add(axis + location, dim, coordinate)
        add('lat' + location, dim, torch.asin(points[:, 2] / radius))
        add('lon' + location, dim, torch.atan2(points[:, 1], points[:, 0]))
        add('indexTo' + location + 'ID', dim, torch.arange(1, sizes[dim] + 1))
        add('bdyMask' + location, dim, torch.zeros(sizes[dim], dtype=torch.int64))
    for name, dims, value in (
        ('cellsOnCell', 'nCells maxEdges', mesh.cells_on_cell + 1),
        ('edgesOnCell', 'nCells maxEdges', mesh.edges_on_cell + 1),
        ('nEdgesOnCell', 'nCells', mesh.n_edges_on_cell),
        ('cellsOnEdge', 'nEdges TWO', mesh.cells_on_edge + 1),
        ('dcEdge', 'nEdges', mesh.dc_edge), ('dvEdge', 'nEdges', mesh.dv_edge),
        ('verticesOnCell', 'nCells maxEdges', mesh.cells_on_cell + 1),
        ('verticesOnEdge', 'nEdges TWO', mesh.cells_on_edge + 1),
        ('cellsOnVertex', 'nVertices vertexDegree', mesh.cells_on_cell + 1),
        ('edgesOnVertex', 'nVertices vertexDegree', mesh.edges_on_cell + 1),
        ('edgesOnEdge', 'nEdges maxEdges2', torch.arange(1, 7).expand(6, -1)),
        ('nEdgesOnEdge', 'nEdges', torch.full((6,), 6)),
        ('weightsOnEdge', 'nEdges maxEdges2', 0.), ('angleEdge', 'nEdges', 0.),
        ('areaCell', 'nCells', torch.pi * radius**2), ('areaTriangle', 'nVertices', torch.pi * radius**2),
        ('kiteAreasOnVertex', 'nVertices vertexDegree', torch.pi * radius**2 / 3.),
        ('meshDensity', 'nCells', 1.), ('nominalMinDc', '', 1.e6),
        ('fEdge', 'nEdges', 0.), ('fVertex', 'nVertices', 0.), ('ter', 'nCells', 0.),
        ('deriv_two', 'nEdges TWO FIFTEEN', 0.),
    ):
        add(name, dims, value)
    for name in ('defc_a', 'defc_b', 'cell_gradient_coef_x', 'cell_gradient_coef_y'):
        add(name, 'nCells maxEdges', 0.)
    assert values.keys() == set(MESH_FIELDS)
    return source, GlobalStatic(values, dimensions, sizes, radius, mesh)
