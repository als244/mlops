"""Price Inkling operators through PyTorch's public counter on storage-free tensors."""

import itertools

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.flop_counter import FlopCounterMode

import mlops.bootstrap  # noqa: F401
from mlops.dispatch import estimate_implementation, weight_gradients_at


def tensor(*shape, dtype=torch.bfloat16, grad=False):
    return torch.empty(shape, dtype=dtype, requires_grad=grad)


def cases(tokens):
    """Real checkpoint geometry. Expected outputs specify both shape and storage dtype."""
    t, h, kv, d, extent = tokens, 24, 8, 128, 1024
    hidden, ff, experts, top_k, rank = 2304, 1152, 128, 8, 32
    a = t * top_k
    f32, i32, i64 = torch.float32, torch.int32, torch.int64
    yield (
        "lora_sum_rows",
        (tensor(a, hidden), tensor(a, dtype=i32), tensor(t, top_k, dtype=i32)),
        t * (top_k - 1) * hidden,
        (tensor(t, hidden),),
    )
    pos = tensor(1, t, dtype=i64)
    x = tensor(1, t, hidden)
    xf = tensor(1, t, hidden, dtype=f32)
    for blocks in (1, 6):
        for queries, storage in itertools.product((1, 2), (f32, torch.bfloat16)):
            states = tensor(1, t, blocks, hidden, dtype=storage)
            q = tensor(queries, hidden, dtype=f32)
            y = tensor(1, t, queries, hidden, dtype=storage)
            args = (states, q, 1e-6)
            rows, scores = t * blocks, t * blocks * queries
            dot = 2 * scores * hidden
            norm = rows * (3 * hidden + 3)
            fwd = norm + 2 * dot + 5 * scores
            yield "attention_residual", args, fwd, (y,)
            for ds, dq in ((True, False), (False, True), (True, True), (False, False)):
                bwd = norm + 2 * dot + 10 * scores if ds or dq else 0
                if ds:
                    bwd += 2 * dot + rows * (6 * hidden + 1)
                if dq:
                    bwd += dot + (t - 1) * queries * hidden
                yield (
                    "attention_residual_backward",
                    (y, *args, ds, dq),
                    bwd,
                    (
                        states if ds else None,
                        q if dq else None,
                    ),
                )

    gain = tensor(hidden, dtype=f32)
    yield "rms_normalize_fp32", (x,), t * (3 * hidden + 3), (xf,)
    yield (
        "rms_concat",
        (x, x, 1e-6, x.dtype),
        6 * t * (hidden + 1),
        (tensor(1, t, 2 * hidden),),
    )
    for head_gain in (None, tensor(h, d, dtype=f32)):
        head_input = tensor(1, t, h, d)
        yield (
            "clip_vector_norm",
            (head_input, 2.0, head_gain, 1e-6),
            t * h * ((3 + int(head_gain is not None)) * d + 4),
            (head_input, tensor(1, t, h, 1, dtype=f32)),
        )
    yield "rms_gain_cast", (xf, gain, 1e-6, x.dtype), t * (4 * hidden + 3), (x,)
    yield "l2_clip_scale", (x, 8.0), t * (2 * hidden + 3), (tensor(1, t, 1, dtype=f32),)
    conv = tensor(hidden, 1, 4)
    for name in ("packed_residual_conv", "packed_residual_conv_dx"):
        yield name, (x, conv, pos), 10 * t * hidden, (x,)
    gate_rank = 64
    low = tensor(1, t, gate_rank, dtype=f32)
    weight = tensor(hidden, gate_rank, dtype=f32)
    yield (
        "normalized_message_gate",
        (x, x, low, weight, weight, gain, 1e-6, x.dtype),
        t * (hidden * (4 * gate_rank + 10) + 3),
        (x,),
    )
    for need_norm in (False, True):
        yield (
            "message_gate_backward_rows",
            (x, x, x, low, weight, weight, gain, 1e-6, need_norm),
            t * hidden * (4 * gate_rank + 26)
            + 2 * t
            + need_norm * (2 * t - 1) * hidden,
            (x, x, xf, xf, gain if need_norm else None),
        )
    kv_input = tensor(1, t, kv * d)
    static = tensor(4, kv * d)
    coeff = tensor(1, t, kv, 4)
    yield (
        "dynamic_residual_conv",
        (kv_input, static, coeff, pos),
        13 * t * kv * d,
        (kv_input,),
    )
    for dx, dc in itertools.product((False, True), repeat=2):
        work = t * kv * d * (int(dx or dc) + 12 * dx + 8 * dc) - dc * t * kv * 4
        yield (
            "dynamic_residual_conv_backward",
            (kv_input, kv_input, static, coeff, pos, dx, dc),
            work,
            (kv_input if dx else None, coeff if dc else None),
        )
    taps = tensor(1, t, hidden, 4)
    yield (
        "residual_tap_mix",
        (taps, tensor(hidden, 4), x, 2.0, False),
        10 * t * hidden,
        (x,),
    )
    gate, gu, gamma = tensor(a, ff), tensor(a, 2 * ff), tensor(a, 1, dtype=f32)
    yield "routed_softcapped_swiglu", (gu, gamma, 4.0, 25.0), 13 * a * ff, (gate,)
    yield (
        "routed_softcapped_swiglu_backward",
        (gate, gu, gamma, 4.0, 25.0),
        a * (26 * ff + ff - 1),
        (gu, gamma),
    )
    yield "sigmoid_gated_value", (xf, x), 5 * t * hidden, (xf,)
    logits, bias = tensor(t, experts, dtype=f32), tensor(experts, dtype=f32)
    for groups in (1, 4):
        work = t * (5 * experts + 8 * top_k + (0 if groups == 1 else groups))
        yield (
            "stable_normalized_sigmoid_topk",
            (logits, bias, top_k, groups, 1, 8.0),
            work,
            (
                tensor(t, top_k, dtype=i64),
                tensor(t, top_k, dtype=f32),
            ),
        )

    q = tensor(1, h, t, d)
    k, v = (tensor(1, kv, t, d) for _ in range(2))
    grad = torch.empty_like(q)
    profile, sink = tensor(1, h, t, extent), tensor(1, h, t, 1)
    features, projection = tensor(1, h, t, 16), tensor(16, extent)
    projection_work = 2 * t * h * 16 * extent
    for window in (0, 1024):
        pairs = sum(min(i, window or t) for i in range(1, t + 1))
        forward = h * (pairs * (4 * d + 6) + 4 * t)
        backward = h * (pairs * (10 * d + 11) + 8 * t) + 2 * t * (h - kv) * d
        for name, tile in (
            ("relative_gqa_query_blocks", (64,)),
            ("relative_gqa_fused", ()),
        ):
            args = (q, k, v, profile, sink, pos, window, *tile)
            yield name, args, forward, (q,)
            yield (
                name + "_backward",
                (grad, *args, True),
                backward,
                (q, k, v, profile, sink),
            )
        args = (q, k, v, features, projection, sink, pos, window, 2)
        yield "projected_relative_gqa", args, forward + projection_work, (q,)
        for trainable in (False, True):
            yield (
                "projected_relative_gqa_backward",
                (grad, *args, trainable),
                (backward + (2 + trainable) * projection_work),
                (q, k, v, features, projection if trainable else None, sink),
            )

    for width, outputs in ((hidden, 2 * ff), (ff, hidden)):
        product = 2 * a * width * outputs
        x, rows, y = tensor(t, width), tensor(a, width), tensor(a, outputs)
        offsets = tensor(experts + 1, dtype=i32)
        order, slots = tensor(a, dtype=i32), tensor(t, top_k, dtype=i32)
        adapter = tensor(experts, rank, width)
        for nv in (False, True):
            payload = tensor(
                experts,
                outputs,
                width // (2 if nv else 1),
                dtype=torch.uint8 if nv else torch.float8_e4m3fn,
            )
            scales = tensor(
                experts,
                outputs,
                width // (16 if nv else 32),
                dtype=torch.float8_e4m3fn if nv else torch.uint8,
            )
            amax = tensor(experts, 1, 1, dtype=f32) if nv else None
            denominator = tensor(1, dtype=f32) if nv else None
            weights = (payload, scales, offsets)
            native = (*weights, amax, denominator)
            for transposed in (False, True):
                yield (
                    "groupwise_expert_linear",
                    (y if transposed else rows, *weights, amax, transposed),
                    (product),
                    (rows if transposed else y,),
                )
            yield (
                "microscaled_expert_dgrad",
                (y, *weights, amax, tensor(dtype=i64)),
                product,
                (rows,),
            )
            yield "microscaled_expert_linear", (rows, *native), product, (y,)
            if not nv:
                yield "block_scaled_mxfp8_expert_linear", (rows, *native), product, (y,)
            for keep in (False, True):
                yield (
                    "routed_microscaled_expert_linear",
                    (x, *native, order, slots, keep, False),
                    (product),
                    (rows if keep else tensor(0, width), y),
                )
            yield (
                "routed_microscaled_lora_up",
                (
                    x,
                    *native,
                    order,
                    slots,
                    adapter,
                    f32,
                    False,
                    True,
                    True,
                ),
                product + 2 * a * width * rank,
                (tensor(a, rank), y),
            )


@pytest.mark.parametrize("tokens", [17, 8192])
def test_inkling_registered_costs(tokens):
    with FakeTensorMode():
        for name, args, expected, expected_outputs in cases(tokens):
            op = getattr(torch.ops.mlops, name).default
            with FlopCounterMode(display=False) as counter:
                result = op(*args)
            assert counter.get_total_flops() == expected, name
            outputs = result if isinstance(result, tuple) else (result,)

            def port(value):
                return None if value is None else (value.shape, value.dtype)

            assert tuple(map(port, outputs)) == tuple(map(port, expected_outputs)), name


@pytest.mark.parametrize(
    "needs,query_grad",
    [
        ([True, True, True], True),
        ([False, True, True], False),
        ([False] * 3, True),
        ([False] * 3, False),
    ],
)
def test_separate_residual_costs_price_live_streams(needs, query_grad):
    with FakeTensorMode():
        tokens, width, nq = 8192, 2304, 4
        states = [tensor(tokens, width) for _ in needs]
        q = tensor(nq, width, dtype=torch.float32)
        ops = torch.ops.mlops
        with FlopCounterMode(display=False) as forward:
            y = ops.attention_residual_streams(states, q, 1e-6)
        rows = tokens * len(states)
        work = rows * (3 * (width + 1) + nq * (4 * width + 5))
        assert forward.get_total_flops() == work
        assert y.shape == (tokens, nq, width) and y.dtype == torch.bfloat16
        with FlopCounterMode(display=False) as backward:
            dx, dq = ops.attention_residual_streams_backward(
                y, states, q, 1e-6, needs, query_grad
            )
        expected = work + 5 * rows * nq if any(needs) or query_grad else 0
        expected += tokens * sum(needs) * (width * (4 * nq + 6) + 1)
        if query_grad:
            expected += 2 * rows * width * nq + (tokens - 1) * q.numel()
        assert backward.get_total_flops() == expected
        assert sum(x.nbytes for x in dx) == sum(needs) * states[0].nbytes
        assert (dq is not None) == query_grad
        if query_grad:
            assert dq.shape == q.shape and dq.dtype == q.dtype


@pytest.mark.parametrize("keep,rank", [(False, 0), (True, 0), (False, 3)])
@pytest.mark.parametrize("nv", [False, True])
def test_semantic_expert_bytes_and_vjp(keep, rank, nv):
    with FakeTensorMode(), weight_gradients_at(torch.float32):
        # Distinct input and output widths expose transposition and packed-nibble errors.
        t, k, n, e, top = 11, 64, 32, 4, 2
        a = t * top
        x = tensor(t, k, grad=True)
        bank = tensor(
            e,
            n,
            k // (2 if nv else 1),
            dtype=torch.uint8 if nv else torch.float8_e4m3fn,
        )
        scales = tensor(e, n, k // (16 if nv else 32), dtype=torch.uint8)
        factor = tensor(e, 1, 1, dtype=torch.float32) if nv else None
        den = tensor(1, dtype=torch.float32) if nv else None
        offsets, order, slots = (
            tensor(e + 1, dtype=torch.int32),
            tensor(a, dtype=torch.int32),
            tensor(t, top, dtype=torch.int32),
        )
        adapter = tensor(e, rank, k, grad=True) if rank else None
        args = x, bank, scales, offsets, factor, den, order, slots, keep, adapter
        packed = e * n * (k // (2 if nv else 1) + k // (16 if nv else 32)) + (
            4 * (e + 1) if nv else 0
        )
        fwd = estimate_implementation("microscaled_expert_linear", *args)
        assert fwd.logical_flops == 2 * a * k * (n + rank)
        assert fwd.logical_bytes_accessed == packed + 4 * (e + 1 + 2 * a) + 2 * (
            t * k + e * rank * k + a * (n + rank + int(keep) * k)
        )
        bwd = estimate_implementation(
            "microscaled_expert_linear", *args, entrypoint="backward"
        )
        assert (
            bwd.logical_flops
            == 2 * a * k * (n + 2 * rank) + (a - t) * k + int(keep or rank > 0) * a * k
        )
        expected = (
            packed
            + 4 * (e + 1 + a)
            + 2 * (e * rank * k + t * k + a * n + int(keep) * a * k)
        )
        if rank:
            expected += 2 * a * rank + 2 * t * k + 4 * a + 4 * e * rank * k
        assert bwd.logical_bytes_accessed == expected


@pytest.mark.parametrize(
    "needs,rank",
    [
        ((False, False, False, False), 0),
        ((True, False, False, False), 0),
        ((True, True, False, False), 0),
        ((True, False, True, True), 3),
        ((False, False, False, True), 3),
    ],
)
def test_objective_counts_softcap_and_exposed_tensors(needs, rank):
    with FakeTensorMode(), weight_gradients_at(torch.float32):
        t, k, v = 13, 16, 47
        dx, dw, da, db = needs
        x, w = tensor(t, k, grad=dx), tensor(v, k, grad=dw)
        a = tensor(rank, k, grad=da) if rank else None
        b = tensor(v, rank, grad=db) if rank else None
        ids = tensor(t, dtype=torch.int64)
        fields = [tensor(t, dtype=torch.bool), tensor(t, dtype=torch.float32)]
        seed_bytes = 2 * t * k * dx + 4 * (v * k * dw + rank * k * da + v * rank * db)
        inputs = 2 * (t * k + v * k + rank * (k + v)) + (8 + 1 + 4) * t
        common = {
            "objective": "cross_entropy",
            "inputs": fields,
            "lora_a": a,
            "lora_b": b,
        }
        normal = estimate_implementation("head_objective", x, w, ids, **common)
        capped = estimate_implementation(
            "head_objective",
            x,
            w,
            ids,
            **common,
            fp32_projection=True,
            logit_softcap=30.0,
        )
        assert capped.logical_flops - normal.logical_flops == 3 * t * v * (
            1 + int(any(needs))
        )
        assert (
            capped.logical_bytes_accessed
            == normal.logical_bytes_accessed
            == inputs + seed_bytes + 4 * (t + 1)
        )
        op = torch.ops.mlops.head_objective_builtin_chunked_fwd.default
        with FlopCounterMode(display=False) as counts:
            result = op(
                x,
                w,
                ids,
                a,
                b,
                1.0,
                "cross_entropy",
                fields,
                [],
                4,
                torch.float32,
                list(needs),
                fp32_projection=True,
                logit_softcap=30.0,
            )
        assert counts.get_total_flops() == capped.logical_flops
        assert sum(z.nbytes for z in result if z is not None) == seed_bytes + 4 * (
            t + 1
        )
        bwd = estimate_implementation(
            "head_objective", x, w, ids, **common, entrypoint="backward"
        )
        assert (
            bwd.logical_flops == t * k * dx + v * k * dw + rank * k * da + v * rank * db
        )
        assert bwd.logical_bytes_accessed == 2 * seed_bytes + (4 if any(needs) else 0)


def test_broadcast_activations_report_real_output_and_work():
    value = torch.randn(1, 11)
    gate = torch.randn(5, 1)
    paired = torch.randn(1, 22)
    for op, args, flops in (
        (torch.ops.mlops.sigmoid_gated_value, (value, gate), 4 * 5 + 5 * 11),
        (
            torch.ops.mlops.routed_softcapped_swiglu,
            (paired, gate, 4.0, 25.0),
            12 * 11 + 5 * 11,
        ),
    ):
        expected = op(*args)
        with (
            FakeTensorMode(allow_non_fake_inputs=True),
            FlopCounterMode(display=False) as counts,
        ):
            out = op(*args)
            assert out.shape == expected.shape == (5, 11)
            assert out.nbytes == expected.nbytes
        assert counts.get_total_flops() == flops


@pytest.mark.parametrize(
    "dx,dw", [(True, False), (False, True), (True, True), (False, False)]
)
def test_chunked_head_gradient_bytes(dx, dw):
    with FakeTensorMode(), weight_gradients_at(torch.float32):
        x, w, ids = tensor(2, 7, 32), tensor(37, 32), tensor(2, 7, dtype=torch.int64)
        entry = torch.ops.mlops.head_loss_builtin_chunked_fwd
        outputs = entry(x, w, ids, 4, 14, torch.float32, dx, dw)
        seed_bytes = int(dx) * 14 * 32 * 2 + int(dw) * 37 * 32 * 4
        assert sum(y.nbytes for y in outputs if y is not None) == 4 + seed_bytes
        flags = {"need_hidden_grad": dx, "need_head_grad": dw}
        fwd = estimate_implementation("head_loss", x, w, ids, **flags)
        assert (
            fwd.logical_bytes_accessed
            == x.nbytes + w.nbytes + ids.nbytes + 4 + seed_bytes
        )
        bwd = estimate_implementation(
            "head_loss", x, w, ids, **flags, entrypoint="backward"
        )
        assert bwd.logical_flops == 14 * 32 * dx + 37 * 32 * dw
        assert bwd.logical_bytes_accessed == 2 * seed_bytes + 4 * int(dx or dw)


@pytest.mark.parametrize("dx,da", [(True, False), (False, True), (False, False)])
def test_expert_vjp_omits_frozen_operands(dx, da):
    with FakeTensorMode(), weight_gradients_at(torch.float32):
        x = tensor(8, 64, grad=dx)
        bank = tensor(2, 32, 64, dtype=torch.float8_e4m3fn)
        scales = tensor(2, 32, 2, dtype=torch.uint8)
        offsets = tensor(3, dtype=torch.int32)
        order, slots = tensor(16, dtype=torch.int32), tensor(8, 2, dtype=torch.int32)
        a = tensor(2, 4, 64, grad=da)
        bwd = estimate_implementation(
            "microscaled_expert_linear",
            x,
            bank,
            scales,
            offsets,
            None,
            None,
            order,
            slots,
            False,
            a,
            entrypoint="backward",
        )
        # Each requested gradient reads the low-rank cotangent and offsets once.
        common = offsets.nbytes + 16 * 4 * 2 if dx or da else 0
        dgrad = (
            bank.nbytes
            + scales.nbytes
            + a.nbytes
            + slots.nbytes
            + 16 * 32 * 2
            + x.nbytes
        )
        wgrad = x.nbytes + order.nbytes + a.numel() * 4
        assert bwd.logical_bytes_accessed == common + dx * dgrad + da * wgrad
        assert (
            bwd.logical_flops
            == dx * (2 * 16 * 64 * (32 + 4) + (16 + 8) * 64) + da * 2 * 16 * 64 * 4
        )
