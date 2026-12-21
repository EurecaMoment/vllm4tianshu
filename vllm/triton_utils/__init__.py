# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.triton_utils.importing import (
    HAS_TRITON,
    TritonLanguagePlaceholder,
    TritonPlaceholder,
)

if TYPE_CHECKING or HAS_TRITON:
    import triton

    # CoreX 4.3 Triton specializes aligned arguments with its native defaults.
    from functools import wraps
    from inspect import signature

    if "do_not_specialize_on_alignment" not in signature(triton.jit).parameters:
        _native_jit = triton.jit

        @wraps(_native_jit)
        def _legacy_jit(*args, **kwargs):
            kwargs.pop("do_not_specialize_on_alignment", None)
            return _native_jit(*args, **kwargs)

        triton.jit = _legacy_jit
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice
else:
    triton = TritonPlaceholder()
    tl = TritonLanguagePlaceholder()
    tldevice = TritonLanguagePlaceholder()

from vllm.triton_utils.tensor_descriptor import use_tensor_descriptor

LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453

__all__ = [
    "HAS_TRITON",
    "triton",
    "tl",
    "tldevice",
    "LOG2E",
    "LOGE2",
    "gluon",
    "gl",
    "aggregate",
    "use_tensor_descriptor",
]


def __getattr__(name: str):
    if name == "gluon":
        from triton.experimental import gluon
        return gluon
    if name == "gl":
        from triton.experimental.gluon import language
        return language
    if name == "aggregate":
        from triton.language.core import _aggregate
        return _aggregate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
