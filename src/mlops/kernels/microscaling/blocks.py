# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling activation block conversions adapted from vLLM. See provenance.json."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tldevice

FP32_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _e2m1(x):
    """The e2m1 code (sign in bit 3) of fp32 `x` rounded to nearest even
    with saturation (`cvt.rn.satfinite`), and its value."""
    a = tl.abs(x)
    code = tl.where(
        a <= 0.25,
        0,
        tl.where(
            a < 0.75,
            1,
            tl.where(
                a <= 1.25,
                2,
                tl.where(
                    a < 1.75,
                    3,
                    tl.where(
                        a <= 2.5, 4, tl.where(a < 3.5, 5, tl.where(a <= 5.0, 6, 7))
                    ),
                ),
            ),
        ),
    ).to(tl.uint32)
    exponent = code >> 1
    mantissa = (code & 1).to(tl.float32)
    value = tl.where(
        exponent == 0,
        mantissa * 0.5,
        tl.where(
            exponent == 1,
            1.0 + mantissa * 0.5,
            tl.where(exponent == 2, 2.0 + mantissa, 4.0 + 2.0 * mantissa),
        ),
    )
    sign = x.to(tl.uint32, bitcast=True) >> 31
    return code | (sign << 3), tl.where(sign != 0, -value, value)


@triton.jit
def _pack_roundtrip(x, HARDWARE: tl.constexpr):
    low, high = tl.split(x)
    if not HARDWARE:
        low_code, low = _e2m1(low)
        high_code, high = _e2m1(high)
        return (low_code | (high_code << 4)).to(tl.uint8), tl.join(low, high)
    packed, halves = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $3, $2; "
        "cvt.u32.u8 $0, b; cvt.rn.f16x2.e2m1x2 $1, b; }",
        "=r,=r,f,f",
        [low, high],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    low = (halves & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return packed.to(tl.uint8), tl.join(low, high).to(tl.float32)


@triton.jit
def _block_error(x, reconstructed):
    groups: tl.constexpr = x.shape[0]
    error = tl.abs(reconstructed - x)
    for width in tl.static_range(3, -1, -1):
        low, high = tl.split(tl.reshape(error, (groups, 1 << width, 2)))
        error = low + high
    return tl.reshape(error, (groups,))


@triton.jit
def _block_scales(block_max, encoder_scale, decoder_scale):
    """The 6.0- and 4.0-based block scales of blocks with max |x| `block_max`
    and their inverses."""
    scale6 = tl.minimum(block_max * (encoder_scale * (1.0 / 6.0)), 448.0)
    scale4 = tl.minimum(block_max * (encoder_scale * 0.25), 448.0)
    scale6 = scale6.to(tl.float8e4nv).to(tl.float32)
    scale4 = scale4.to(tl.float8e4nv).to(tl.float32)
    inverse6 = tl.minimum(tl.div_rn(1.0, scale6 * decoder_scale), FP32_MAX)
    inverse4 = tl.minimum(tl.div_rn(1.0, scale4 * decoder_scale), FP32_MAX)
    return scale6, scale4, inverse6, inverse4


@triton.jit
def _quantize_block(
    x,
    encoder_scale,
    decoder_scale,
    outer_scale,
    BLOCK: tl.constexpr,
    HARDWARE: tl.constexpr,
):
    x = tl.reshape(x, (BLOCK // 16, 16))
    scale6, scale4, inverse6, inverse4 = _block_scales(
        tl.max(tl.abs(x), 1), encoder_scale, decoder_scale
    )
    packed6, rounded6 = _pack_roundtrip(
        tl.reshape(x * inverse6[:, None], (BLOCK // 16, 8, 2)), HARDWARE
    )
    packed4, rounded4 = _pack_roundtrip(
        tl.reshape(x * inverse4[:, None], (BLOCK // 16, 8, 2)), HARDWARE
    )
    reconstructed6 = tl.reshape(rounded6, (BLOCK // 16, 16)) * scale6[:, None]
    reconstructed4 = tl.reshape(rounded4, (BLOCK // 16, 16)) * scale4[:, None]
    error6 = _block_error(x, reconstructed6 * outer_scale)
    error4 = _block_error(x, reconstructed4 * outer_scale)
    choose4 = error4 < error6
    packed = tl.reshape(tl.where(choose4[:, None], packed4, packed6), (BLOCK // 2,))
    scales = tl.where(choose4, scale4, scale6).to(tl.float8e4nv)
    return packed, scales


@triton.jit
def _mxfp8_block(groups):
    amax = tl.max(tl.abs(groups), 1)
    raw_scale = amax * (1.0 / 448.0)
    min_scale = tl.full((), 2.0**-127, tl.float32)
    exponent = ((raw_scale.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = tl.where(raw_scale <= min_scale, 0, tl.minimum(exponent, 254))
    exponent = tl.where(raw_scale != raw_scale, 255, exponent)  # noqa: PLR0124 -- Triton NaN test
    scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), min_scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    inverse = tl.where(exponent == 0, 2.0**127, tldevice.rcp_rn(scale))
    inverse = tl.where(exponent == 255, 0.0, inverse)
    values = groups * inverse[:, None]
    values = tl.minimum(
        tl.maximum(values, -448.0), 448.0, propagate_nan=tl.PropagateNan.ALL
    )
    return values.to(tl.float8e4nv), exponent
