"""Classic NetCDF header reservation at the serialization boundary only."""

import ctypes
from functools import cache

from netCDF4 import _netCDF4


@cache
def _enddef_with_padding():
    # Use the exact netCDF-C library already loaded by netCDF4-python.
    library = ctypes.CDLL(_netCDF4.__file__)
    function = library.nc__enddef
    function.argtypes = (ctypes.c_int, *([ctypes.c_size_t] * 4))
    function.restype = ctypes.c_int
    return function


def reserve_header(dataset):
    """Reserve header space after the first fixed variable, before any data.

    netCDF4-python ends define mode after each variable and attribute. Without
    padding, even unwritten fixed arrays move when the classic header grows.
    All remaining metadata must precede data writes as record growth cannot
    use this padding. No additional numerical library or backend is loaded.
    """
    if dataset.data_model.startswith("NETCDF4"):
        return
    dataset._redef()
    status = _enddef_with_padding()(dataset._grpid, 256 * 1024, 4, 0, 4)
    if status:
        raise OSError(status, "could not reserve classic NetCDF header space")
