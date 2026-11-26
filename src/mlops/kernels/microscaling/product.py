"""Row-major activation quantization and grouped block-scaled GEMMs for frozen banks."""

import torch
import triton
import triton.language as tl

from ..moe_grouped_gemm import _tile_prefix
from .blocks import FP32_MAX, _mxfp8_block, _quantize_block


def _quantizer_name(specialization):
    routed = str(specialization.signature["Order"]).startswith("*")
    prefix = "gather_quantize" if routed else "quantize"
    fmt = "nvfp4" if specialization.constants["FP4"] else "mxfp8"
    return f"_{prefix}_{fmt}"


@triton.jit(repr=_quantizer_name)
def _quantize(
    X,
    Q,
    S,
    A,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    FP4: tl.constexpr,
    HARDWARE: tl.constexpr,
    BLOCK: tl.constexpr,
    Order=None,
    Routed=None,
    TOP_K: tl.constexpr = 1,
    ORDER_STRIDE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    source = row
    if Order is not None:
        source = tl.load(Order + row * ORDER_STRIDE).to(tl.int64) // TOP_K
    value = tl.load(X + source * SX0 + col * SX1, col < K, other=0)
    if Routed is not None:
        tl.store(Routed + row * K + col, value, col < K)
    x = value.to(tl.float32)
    if FP4:
        amax = tl.max(tl.abs(x), 0)
        encoder = tl.minimum(tl.div_rn(1536.0, amax), FP32_MAX)
        packed, scales = _quantize_block(
            x, encoder, tl.div_rn(1.0, encoder), amax * (1.0 / 1536.0), BLOCK, HARDWARE
        )
        pair = tl.arange(0, BLOCK // 2)
        group = tl.arange(0, BLOCK // 16)
        tl.store(Q + row * (K // 2) + pair, packed, pair < K // 2)
        tl.store(S + row * (K // 16) + group, scales, group < K // 16)
        tl.store(A + row, amax)
    else:
        values, exponent = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
        group = tl.arange(0, BLOCK // 32)
        tl.store(Q + row * K + col, tl.reshape(values, (BLOCK,)), col < K)
        tl.store(S + row * (K // 32) + group, exponent, group < K // 32)


def quantize(x, fp4, *, order=None, routed=None, top_k=1):
    k = x.shape[1]
    m = x.shape[0] if order is None else order.numel()
    payload = torch.empty(
        (m, k // 2 if fp4 else k),
        device=x.device,
        dtype=torch.uint8 if fp4 else torch.float8_e4m3fn,
    )
    scales = torch.empty(
        (m, k // (16 if fp4 else 32)),
        device=x.device,
        dtype=torch.float8_e4m3fn if fp4 else torch.uint8,
    )
    amax = x.new_empty((m if fp4 else 0,), dtype=torch.float32)
    if m:
        quantize_into(
            x, payload, scales, amax, fp4, order=order, routed=routed, top_k=top_k
        )
    return payload, scales, amax


def quantize_into(x, payload, scales, amax, fp4, *, order=None, routed=None, top_k=1):
    """Encode sorted or gathered rows directly into caller-owned scratch."""
    m, k = payload.shape[0], x.shape[1]
    _quantize[(m,)](
        x,
        payload,
        scales,
        amax,
        k,
        *x.stride(),
        fp4,
        torch.cuda.get_device_capability(x.device)[0] >= 10,
        triton.next_power_of_2(k),
        order,
        routed,
        top_k,
        1 if order is None else order.stride(0),
        enable_fp_fusion=False,
    )


@triton.jit
def _microscaled_expert_gemm(
    A,
    AS,
    Amax,
    W,
    WS,
    WAmax,
    Denom,
    O,
    Ends,
    Prefix,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    FP4: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SW2: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    SF: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_SCALED_MX: tl.constexpr = False,
    SOFTWARE_FP4: tl.constexpr = False,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Prefix + E):
        return
    lo, hi = 0, E
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tl.load(Prefix + mid) <= tile:
            lo = mid
        else:
            hi = mid - 1
    e = lo.to(tl.int64)
    m = (tl.load(Ends + e) + (tile - tl.load(Prefix + e)) * BM + tl.arange(0, BM)).to(
        tl.int64
    )
    valid = m < tl.load(Ends + e + 1)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        if FP4 and not SOFTWARE_FP4:
            k = start // 2 + tl.arange(0, BK // 2)
            g = start // 16 + tl.arange(0, BK // 16)
            a = tl.load(
                A + m[:, None] * (K // 2) + k[None, :],
                valid[:, None] & (k[None, :] < K // 2),
                other=0,
            )
            sa = tl.load(
                AS + m[:, None] * (K // 16) + g[None, :],
                valid[:, None] & (g[None, :] < K // 16),
                other=0.0,
            )
            w = tl.load(
                W + e * SW0 + n[None, :] * SW1 + k[:, None] * SW2,
                (n[None, :] < N) & (k[:, None] < K // 2),
                other=0,
            )
            sw = tl.load(
                WS + e * SS0 + n[:, None] * SS1 + g[None, :] * SS2,
                (n[:, None] < N) & (g[None, :] < K // 16),
                other=0.0,
            )
            acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
        elif FP4:
            # Hopper can consume the released FP4 values and FP8 block scales
            # through BF16 MMA. The two outer scales still follow accumulation.
            k = start + tl.arange(0, BK)
            aa = tl.load(
                A + m[:, None] * (K // 2) + k[None, :] // 2,
                valid[:, None] & (k[None, :] < K),
                other=0,
            )
            sa = tl.load(
                AS + m[:, None] * (K // 16) + k[None, :] // 16,
                valid[:, None] & (k[None, :] < K),
                other=0.0,
            )
            ww = tl.load(
                W + e * SW0 + n[None, :] * SW1 + (k[:, None] // 2) * SW2,
                (n[None, :] < N) & (k[:, None] < K),
                other=0,
            )
            sw = tl.load(
                WS + e * SS0 + n[None, :] * SS1 + (k[:, None] // 16) * SS2,
                (n[None, :] < N) & (k[:, None] < K),
                other=0.0,
            )
            a = (_unpack_e2m1(aa, k[None, :]) * sa.to(tl.float32)).to(tl.bfloat16)
            w = (_unpack_e2m1(ww, k[:, None]) * sw.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(a, w, acc)
        else:
            k = start + tl.arange(0, BK)
            a = tl.load(
                A + m[:, None] * K + k[None, :],
                valid[:, None] & (k[None, :] < K),
                other=0.0,
            )
            w = tl.load(
                W + e * SW0 + n[None, :] * SW1 + k[:, None] * SW2,
                (n[None, :] < N) & (k[:, None] < K),
                other=0.0,
            )
            if BLOCK_SCALED_MX:
                group = start // 32 + tl.arange(0, BK // 32)
                sa = tl.load(
                    AS + m[:, None] * (K // 32) + group[None, :],
                    valid[:, None] & (group[None, :] < K // 32),
                    other=0,
                )
                sw = tl.load(
                    WS + e * SS0 + n[:, None] * SS1 + group[None, :] * SS2,
                    (n[:, None] < N) & (group[None, :] < K // 32),
                    other=0,
                )
                acc = tl.dot_scaled(a, sa, "e4m3", w, sw, "e4m3", acc)
            else:
                sa = tl.load(
                    AS + m[:, None] * (K // 32) + k[None, :] // 32,
                    valid[:, None] & (k[None, :] < K),
                    other=0,
                )
                sw = tl.load(
                    WS + e * SS0 + n[None, :] * SS1 + (k[:, None] // 32) * SS2,
                    (n[None, :] < N) & (k[:, None] < K),
                    other=0,
                )
                a = (a.to(tl.float32) * _power_of_two(sa)).to(tl.bfloat16)
                w = (w.to(tl.float32) * _power_of_two(sw)).to(tl.bfloat16)
                acc = tl.dot(a, w, acc)
    if FP4:
        row_scale = (
            tl.load(Amax + m, valid, other=0) * tl.load(WAmax + e * SF)
        ) * tl.div_rn(1.0, 1536.0 * tl.load(Denom))
        acc *= row_scale[:, None]
    tl.store(O + m[:, None] * N + n[None, :], acc, valid[:, None] & (n[None, :] < N))


@triton.jit
def _unpack_e2m1(byte, column):
    code = (byte >> ((column % 2) * 4)) & 15
    magnitude = code & 7
    absolute = tl.where(
        magnitude < 2,
        magnitude * 0.5,
        tl.exp2(((magnitude >> 1).to(tl.int32) - 1).to(tl.float32))
        * (1 + (magnitude & 1) * 0.5),
    )
    return tl.where(code >= 8, -absolute, absolute)


@triton.jit
def _power_of_two(e):
    bits = tl.where(e == 0, 0x00400000, e.to(tl.uint32) << 23)
    return tl.where(e == 255, float("nan"), bits.to(tl.float32, bitcast=True))


def native_product(
    x,
    payload,
    scales,
    offsets,
    weight_amax,
    denominator,
    *,
    order=None,
    routed=None,
    top_k=1,
    block_scaled_mx=False,
):
    fp4 = weight_amax is not None
    major, _ = torch.cuda.get_device_capability(x.device)
    software_fp4 = fp4 and major == 9
    if fp4 and major < 9:
        raise ValueError("checkpoint NVFP4 expert GEMM requires Hopper or Blackwell")
    m = x.shape[0] if order is None else order.numel()
    n = payload.shape[1]
    result = x.new_empty((m, n))
    if m:
        act, act_scale, amax = quantize(x, fp4, order=order, routed=routed, top_k=top_k)
        bm, bn, bk = 32, 64, 512 if fp4 and not software_fp4 else 128
        scaled_grouped_mm_out(
            act,
            act_scale,
            amax,
            payload,
            scales,
            weight_amax,
            denominator,
            offsets,
            result,
            block_scaled_mx,
            software_fp4,
            (bm, bn, bk, 4),
        )
    return result


def scaled_grouped_mm_out(
    act,
    act_scale,
    amax,
    payload,
    scales,
    weight_amax,
    denominator,
    offsets,
    result,
    block_scaled_mx,
    software_fp4,
    tiles,
):
    """Project already encoded rows into a contiguous output with the supplied bank."""
    fp4 = weight_amax is not None
    m, n = result.shape
    e = payload.shape[0]
    k = act.shape[1] * (2 if fp4 else 1)
    bm, bn, bk, warps = tiles
    prefix = _tile_prefix(offsets, bm)
    grid = (triton.cdiv(m, bm) + e, triton.cdiv(n, bn))
    _microscaled_expert_gemm[grid](
        act,
        act_scale,
        amax,
        payload,
        scales,
        weight_amax if fp4 else amax,
        denominator if fp4 else amax,
        result,
        offsets,
        prefix,
        e,
        n,
        k,
        fp4,
        *payload.stride(),
        *scales.stride(),
        weight_amax.stride(0) if fp4 else 0,
        bm,
        bn,
        bk,
        block_scaled_mx,
        software_fp4,
        num_stages=2,
        num_warps=warps,
    )
