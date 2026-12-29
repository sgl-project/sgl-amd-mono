# SPDX-License-Identifier: Apache-2.0
"""Use the image's AITER buffer primitives only while FlyDSL traces the kernel.

Host-side schedule inspection and CPU tests must not import the ROCm runtime.
"""


def _ops():
    from sgl_amd_mono.common.ops import bo

    return bo


def create_buffer_resource(*args, **kwargs):
    return _ops().create_buffer_resource(*args, **kwargs)


def create_buffer_resource_from_addr(*args, **kwargs):
    return _ops().create_buffer_resource_from_addr(*args, **kwargs)


def buffer_load(*args, **kwargs):
    return _ops().buffer_load(*args, **kwargs)


def buffer_store(*args, **kwargs):
    return _ops().buffer_store(*args, **kwargs)


def get_element_ptr(*args, **kwargs):
    return _ops().get_element_ptr(*args, **kwargs)
