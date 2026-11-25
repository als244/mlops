"""Direct four-tap gathers for the dynamic depthwise K/V convolution."""

import triton
import triton.language as tl


@triton.jit
def _dynamic_residual_conv(
    X,
    Static,
    Dynamic,
    Positions,
    Grad,
    Out,
    DCoeff,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
    SC: tl.constexpr,
    SP: tl.constexpr,
    SG: tl.constexpr,
    BACKWARD: tl.constexpr,
    DX: tl.constexpr,
    DC: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    h, b = tl.program_id(1), tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BD)
    ch = h * D + d
    live = (t[:, None] < T) & (d[None, :] < D)
    xp = X + b * SX[0] + t[:, None] * SX[1] + ch[None, :] * SX[2]
    cp = Dynamic + b * SC[0] + t * SC[1] + h * SC[2]
    pp = Positions + b * SP[0] + t * SP[1]
    pos = tl.load(pp, t < T, other=-1)
    if BACKWARD:
        gp = Grad + b * SG[0] + t[:, None] * SG[1] + ch[None, :] * SG[2]
        g = tl.load(gp, live, other=0).to(tl.float32) * (1.0 / 3.0)
    else:
        center = tl.load(xp, live, other=0).to(tl.float32)
    even = tl.full((BT, BD), 0, tl.float32)
    odd = tl.full((BT, BD), 0, tl.float32)
    for lag in tl.static_range(4):
        if not BACKWARD or DC:
            valid = (t >= lag) & (pos >= lag)
            x = tl.load(xp - lag * SX[1], live & valid[:, None], other=0).to(tl.float32)
        if not BACKWARD or DX:
            w = tl.load(Static + lag * SW[0] + ch * SW[1], d < D, other=0).to(
                tl.float32
            )
        if not BACKWARD:
            c = tl.load(cp + lag * SC[3], t < T, other=0).to(tl.float32)
            product = x * (w[None, :] + c[:, None])
            # Match the four-element FP32 reduction tree of the checkpoint path.
            if lag % 2:
                odd += product
            else:
                even += product
        else:
            if DC:
                dc = tl.sum(x * g, 1)
                tl.store(DCoeff + (((b * T + t) * H + h) * 4 + lag), dc, t < T)
            if DX:
                valid = tl.load(pp + lag * SP[1], t + lag < T, other=-1) >= lag
                g1 = tl.load(gp + lag * SG[1], live & valid[:, None], other=0).to(
                    tl.float32
                )
                c = tl.load(cp + lag * (SC[1] + SC[3]), t + lag < T, other=0).to(
                    tl.float32
                )
                even += (g1 * (1.0 / 3.0)) * (w[None, :] + c[:, None])
    if not BACKWARD or DX:
        if BACKWARD:
            result = even + g
        else:
            result = (even + odd + center) * (1.0 / 3.0)
        tl.store(Out + (b * T + t[:, None]) * (H * D) + ch[None, :], result, live)


def dynamic_conv(x, static, coeff, pos, grad=None, *, dx=True, dc=False):
    batch, length, heads, _ = coeff.shape
    dim = x.shape[-1] // heads
    out = x.new_empty(x.shape) if dx else None
    dcoeff = coeff.new_empty(coeff.shape) if dc else None
    if batch and length:
        bt = 8
        _dynamic_residual_conv[(triton.cdiv(length, bt), heads, batch)](
            x,
            static,
            coeff,
            pos,
            x if grad is None else grad,
            x if out is None else out,
            coeff if dcoeff is None else dcoeff,
            length,
            heads,
            dim,
            x.stride(),
            static.stride(),
            coeff.stride(),
            (0 if pos.shape[0] == 1 else pos.stride(0), pos.stride(1)),
            x.stride() if grad is None else grad.stride(),
            grad is not None,
            dx,
            dc,
            bt,
            triton.next_power_of_2(dim),
            enable_fp_fusion=False,
        )
    return out, dcoeff
