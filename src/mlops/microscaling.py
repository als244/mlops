"""Portable numerical reference for Inkling block-scaled expert projections."""

import torch


def power_of_two(exponents):
    value = torch.exp2(exponents.float() - 127.0)
    return value.masked_fill(exponents == 255, float("nan"))


def mxfp8_scale(values):
    raw = values.abs().amax(-1) * (1.0 / 448.0)
    exp = ((raw.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    exp = torch.where(raw <= 2.0**-127, 0, exp.clamp_max(254)).to(torch.uint8)
    return torch.where(raw.isnan(), 255, exp)


def mxfp8(values, random=None):
    """Return E4M3 values and UE8M0 scales over the last groups of 32."""
    groups = values.float().unflatten(-1, (-1, 32))
    exponents = mxfp8_scale(groups)
    scale = power_of_two(exponents)
    scaled = (groups * scale.reciprocal().unsqueeze(-1)).clamp(-448.0, 448.0)
    if random is not None:
        mag = scaled.abs()
        ulp = torch.exp2(torch.floor(torch.log2(mag)).clamp_min(-6) - 3)
        units = mag / ulp
        low = units.floor()
        rounded = (low + (random.reshape_as(groups) < (units - low))) * ulp
        scaled = rounded.copysign(scaled)
    return scaled.flatten(-2).to(torch.float8_e4m3fn), exponents


def nvfp4(values):
    """Return packed E2M1, E4M3 block scales and the unscaled toplevel row amax."""
    group = values.float().unflatten(-1, (-1, 16))
    block_max = group.abs().amax(-1)
    amax = block_max.amax(-1)
    limit = torch.finfo(torch.float32).max
    encoder = (1536.0 / amax).clamp_max(limit)
    decoder = encoder.reciprocal()
    levels = group.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

    def candidate(divisor):
        scale = (
            (block_max * (encoder * (1.0 / divisor)).unsqueeze(-1))
            .clamp_max(448)
            .to(torch.float8_e4m3fn)
            .float()
        )
        inverse = (scale * decoder.unsqueeze(-1)).reciprocal().clamp_max(limit)
        x = group * inverse.unsqueeze(-1)
        mag = x.abs()
        code = (
            (mag > 0.25).int()
            + (mag >= 0.75)
            + (mag > 1.25)
            + (mag >= 1.75)
            + (mag > 2.5)
            + (mag >= 3.5)
            + (mag > 5.0)
        ).long()
        rounded = levels[code].copysign(x)
        error = (
            (rounded * scale.unsqueeze(-1)) * (amax * (1.0 / 1536.0))[:, None, None]
            - group
        ).abs()
        for _ in range(4):
            error = error[..., 0::2] + error[..., 1::2]
        code = code.to(torch.uint8) | (x.signbit().to(torch.uint8) << 3)
        return code[..., ::2] | (code[..., 1::2] << 4), scale, error.squeeze(-1)

    q6, s6, e6 = candidate(6.0)
    q4, s4, e4 = candidate(4.0)
    select = e4 < e6
    return (
        torch.where(select.unsqueeze(-1), q4, q6).flatten(-2),
        torch.where(select, s4, s6).to(torch.float8_e4m3fn),
        amax,
    )
