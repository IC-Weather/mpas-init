"""Select storage from variable sizes before opening an output file."""


def netcdf_format(fields):
    # CDF-2 limits ordinary variables to 2**32 - 4 bytes. The writers can
    # promote real values to float64, so use eight bytes per element here.
    if any(value.numel() * 8 > 2**32 - 4 for value in fields.values()):
        return "NETCDF3_64BIT_DATA"
    return "NETCDF3_64BIT_OFFSET"
