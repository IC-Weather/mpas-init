"""Allocation policy for declared cold-start constants, with unchanged values."""


def cold_start_zeros(reference, shape, *, compact):
    """Compact views are read-only preparation buffers; ordinary APIs own dense fields."""
    return reference.new_zeros(()).expand(shape) if compact else reference.new_zeros(shape)
