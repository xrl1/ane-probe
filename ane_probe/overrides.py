"""Per-op override build functions and the OP_OVERRIDES registry."""

import numpy as np

from coremltools.converters.mil._deployment_compatibility import AvailableTarget as target
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types

from .builder import make_prog


def _build_batch_norm(tv):
    C = 4
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, C, 8, 8), dtype=types.fp16)},
        lambda f: mb.batch_norm(
            x=f.inputs["input_0"],
            mean=np.zeros(C, dtype=np.float16),
            variance=np.ones(C, dtype=np.float16),
        ),
        tv,
    )


def _build_batch_to_space(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(4, 1, 2, 2), dtype=types.fp16)},
        lambda f: mb.batch_to_space(
            x=f.inputs["input_0"],
            block_shape=np.array([2, 2], dtype=np.int32),
            crops=np.array([[0, 0], [0, 0]], dtype=np.int32),
        ),
        tv,
    )


def _build_conv_transpose(tv):
    C_in, C_out = 2, 4
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, C_in, 8, 8), dtype=types.fp16)},
        lambda f: mb.conv_transpose(
            x=f.inputs["input_0"],
            weight=np.random.randn(C_in, C_out, 3, 3).astype(np.float16),
        ),
        tv,
    )


def _build_crop(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16)},
        lambda f: mb.crop(
            x=f.inputs["input_0"],
            crop_height=np.array([1, 1], dtype=np.int32),
            crop_width=np.array([1, 1], dtype=np.int32),
        ),
        tv,
    )


def _build_crop_resize(tv):
    if tv >= target.iOS17:
        boxes = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float16)
        box_indices = np.array([0], dtype=np.int32)
        func_inputs = {"input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16)}
        with Function(func_inputs, opset_version=tv) as ssa_fun:
            result = mb.crop_resize(
                x=ssa_fun.inputs["input_0"],
                boxes=boxes,
                box_indices=box_indices,
                target_height=4,
                target_width=4,
                normalized_coordinates=True,
                box_coordinate_mode="CORNERS_HEIGHT_FIRST",
                sampling_mode="DEFAULT",
            )
            ssa_fun.set_outputs([result])
        prog = Program()
        prog.add_function("main", ssa_fun)
        return prog
    else:
        roi = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float16).reshape(1, 1, 4, 1, 1)
        return make_prog(
            {"input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16)},
            lambda f: mb.crop_resize(
                x=f.inputs["input_0"],
                roi=roi,
                target_height=4,
                target_width=4,
                normalized_coordinates=True,
                box_coordinate_mode="CORNERS_HEIGHT_FIRST",
                sampling_mode="DEFAULT",
            ),
            tv,
        )


def _build_expand_dims(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.expand_dims(x=f.inputs["input_0"], axes=[0]),
        tv,
    )


def _build_fill(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.add(
            x=f.inputs["input_0"],
            y=mb.fill(shape=np.array([8, 8], dtype=np.int32), value=np.float16(1.0)),
        ),
        tv,
    )


def _build_gather_nd(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(4, 4), dtype=types.fp16)},
        lambda f: mb.gather_nd(
            x=f.inputs["input_0"],
            indices=np.array([[0, 1], [1, 0], [2, 3]], dtype=np.int32),
        ),
        tv,
    )


def _build_gru(tv):
    seq_len, batch, input_size, hidden_size = 4, 1, 8, 8
    dt = types.fp16 if tv >= target.iOS17 else types.fp32
    np_dt = np.float16 if tv >= target.iOS17 else np.float32
    return make_prog(
        {"input_0": mb.placeholder(shape=(seq_len, batch, input_size), dtype=dt)},
        lambda f: mb.gru(
            x=f.inputs["input_0"],
            initial_h=np.zeros((batch, hidden_size), dtype=np_dt),
            weight_ih=np.random.randn(3 * hidden_size, input_size).astype(np_dt),
            weight_hh=np.random.randn(3 * hidden_size, hidden_size).astype(np_dt),
            direction="forward",
            output_sequence=False,
        ),
        tv,
    )


def _build_layer_norm(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, 8, 8), dtype=types.fp16)},
        lambda f: mb.layer_norm(
            x=f.inputs["input_0"],
            axes=[-1],
            epsilon=1e-5,
        ),
        tv,
    )


def _build_linear(tv):
    D_in, D_out = 8, 4
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, 8, D_in), dtype=types.fp16)},
        lambda f: mb.linear(
            x=f.inputs["input_0"],
            weight=np.random.randn(D_out, D_in).astype(np.float16),
        ),
        tv,
    )


def _build_lstm(tv):
    seq_len, batch, input_size, hidden_size = 4, 1, 8, 8
    dt = types.fp16 if tv >= target.iOS17 else types.fp32
    np_dt = np.float16 if tv >= target.iOS17 else np.float32
    return make_prog(
        {"input_0": mb.placeholder(shape=(seq_len, batch, input_size), dtype=dt)},
        lambda f: mb.lstm(
            x=f.inputs["input_0"],
            initial_h=np.zeros((batch, hidden_size), dtype=np_dt),
            initial_c=np.zeros((batch, hidden_size), dtype=np_dt),
            weight_ih=np.random.randn(4 * hidden_size, input_size).astype(np_dt),
            weight_hh=np.random.randn(4 * hidden_size, hidden_size).astype(np_dt),
            direction="forward",
            output_sequence=False,
        ),
        tv,
    )


def _build_non_maximum_suppression(tv):
    n, B, K = 1, 4, 1
    if tv >= target.iOS17:
        return make_prog(
            {
                "input_0": mb.placeholder(shape=(n, 4, B), dtype=types.fp16),
                "input_1": mb.placeholder(shape=(n, K, B), dtype=types.fp16),
            },
            lambda f: mb.non_maximum_suppression(
                boxes=f.inputs["input_0"],
                scores=f.inputs["input_1"],
                iou_threshold=np.float16(0.5),
                max_boxes=2,
            ),
            tv,
        )
    else:
        return make_prog(
            {
                "input_0": mb.placeholder(shape=(n, B, 4), dtype=types.fp16),
                "input_1": mb.placeholder(shape=(n, B, K), dtype=types.fp16),
            },
            lambda f: mb.non_maximum_suppression(
                boxes=f.inputs["input_0"],
                scores=f.inputs["input_1"],
                iou_threshold=np.float16(0.5),
                score_threshold=np.float16(0.0),
                max_boxes=2,
            ),
            tv,
        )


def _build_one_hot(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8,), dtype=types.int32)},
        lambda f: mb.one_hot(
            indices=f.inputs["input_0"],
            one_hot_vector_size=8,
        ),
        tv,
    )


def _build_pad(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.pad(
            x=f.inputs["input_0"],
            pad=np.array([1, 1, 1, 1], dtype=np.int32),
        ),
        tv,
    )


def _build_pixel_unshuffle(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16)},
        lambda f: mb.pixel_unshuffle(
            x=f.inputs["input_0"],
            downscale_factor=np.uint32(2),
        ),
        tv,
    )


def _build_prelu(tv):
    C = 4
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, C, 8, 8), dtype=types.fp16)},
        lambda f: mb.prelu(
            x=f.inputs["input_0"],
            alpha=np.ones(C, dtype=np.float16) * 0.1,
        ),
        tv,
    )


def _build_random_bernoulli(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp32)},
        lambda f: mb.add(
            x=f.inputs["input_0"],
            y=mb.random_bernoulli(shape=np.array([8, 8], dtype=np.int32)),
        ),
        tv,
    )


def _build_random_normal(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp32)},
        lambda f: mb.add(
            x=f.inputs["input_0"],
            y=mb.random_normal(shape=np.array([8, 8], dtype=np.int32)),
        ),
        tv,
    )


def _build_random_uniform(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp32)},
        lambda f: mb.add(
            x=f.inputs["input_0"],
            y=mb.random_uniform(shape=np.array([8, 8], dtype=np.int32)),
        ),
        tv,
    )


def _build_range_1d(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8,), dtype=types.fp32)},
        lambda f: mb.add(
            x=f.inputs["input_0"],
            y=mb.range_1d(
                start=np.float32(0),
                end=np.float32(8),
                step=np.float32(1),
            ),
        ),
        tv,
    )


def _build_reshape(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.reshape(x=f.inputs["input_0"], shape=[2, 32]),
        tv,
    )


def _build_reverse_sequence(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 4), dtype=types.fp16)},
        lambda f: mb.reverse_sequence(
            x=f.inputs["input_0"],
            lengths=np.array([3, 4, 5, 2], dtype=np.int32),
            seq_axis=0,
            batch_axis=1,
        ),
        tv,
    )


def _build_rnn(tv):
    seq_len, batch, input_size, hidden_size = 4, 1, 8, 8
    dt = types.fp16 if tv >= target.iOS17 else types.fp32
    np_dt = np.float16 if tv >= target.iOS17 else np.float32
    return make_prog(
        {"input_0": mb.placeholder(shape=(seq_len, batch, input_size), dtype=dt)},
        lambda f: mb.rnn(
            x=f.inputs["input_0"],
            initial_h=np.zeros((batch, hidden_size), dtype=np_dt),
            weight_ih=np.random.randn(hidden_size, input_size).astype(np_dt),
            weight_hh=np.random.randn(hidden_size, hidden_size).astype(np_dt),
            direction="forward",
            output_sequence=False,
        ),
        tv,
    )


def _build_scatter(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(4, 4), dtype=types.fp16)},
        lambda f: mb.scatter(
            data=f.inputs["input_0"],
            indices=np.array([0, 2], dtype=np.int32),
            updates=np.random.randn(2, 4).astype(np.float16),
        ),
        tv,
    )


def _build_scatter_nd(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(4, 4), dtype=types.fp16)},
        lambda f: mb.scatter_nd(
            data=f.inputs["input_0"],
            indices=np.array([[0], [2]], dtype=np.int32),
            updates=np.random.randn(2, 4).astype(np.float16),
        ),
        tv,
    )


def _build_slice_by_index(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.slice_by_index(
            x=f.inputs["input_0"],
            begin=[0, 0],
            end=[4, 4],
        ),
        tv,
    )


def _build_slice_by_size(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.slice_by_size(
            x=f.inputs["input_0"],
            begin=[0, 0],
            size=[4, 4],
        ),
        tv,
    )


def _build_softplus_parametric(tv):
    C = 4
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, C, 8, 8), dtype=types.fp16)},
        lambda f: mb.softplus_parametric(
            x=f.inputs["input_0"],
            alpha=np.ones(C, dtype=np.float16),
            beta=np.ones(C, dtype=np.float16),
        ),
        tv,
    )


def _build_space_to_batch(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16)},
        lambda f: mb.space_to_batch(
            x=f.inputs["input_0"],
            block_shape=np.array([2, 2], dtype=np.int32),
            paddings=np.array([[0, 0], [0, 0]], dtype=np.int32),
        ),
        tv,
    )


def _build_split(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.split(x=f.inputs["input_0"], num_splits=2, axis=0),
        tv,
    )


def _build_tile(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.tile(x=f.inputs["input_0"], reps=[1, 2]),
        tv,
    )


def _build_transpose(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.transpose(x=f.inputs["input_0"], perm=[1, 0]),
        tv,
    )


def _build_clip(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.clip(
            x=f.inputs["input_0"],
            alpha=np.float16(-1.0),
            beta=np.float16(1.0),
        ),
        tv,
    )


def _build_resize(tv):
    func_inputs = {
        "input_0": mb.placeholder(shape=(1, 1, 8, 8), dtype=types.fp16),
        "input_1": mb.placeholder(shape=(2,), dtype=types.int32),
    }
    with Function(func_inputs, opset_version=tv) as ssa_fun:
        result = mb.resize(
            x=ssa_fun.inputs["input_0"],
            shape=ssa_fun.inputs["input_1"],
            resized_dims=np.array([2, 3], dtype=np.uint32),
        )
        ssa_fun.set_outputs([result])
    prog = Program()
    prog.add_function("main", ssa_fun)
    return prog


def _build_slice_update(tv):
    return make_prog(
        {"input_0": mb.placeholder(shape=(8, 8), dtype=types.fp16)},
        lambda f: mb.slice_update(
            x=f.inputs["input_0"],
            update=np.random.randn(4, 4).astype(np.float16),
            begin=np.array([0, 0], dtype=np.int32),
            end=np.array([4, 4], dtype=np.int32),
        ),
        tv,
    )


# Override registry
OP_OVERRIDES = {
    # --- Constexpr ops: compile-time weight decompression, cannot test with compute plan ---
    "constexpr_affine_dequantize": {"skip": True, "reason": "constexpr: compile-time weight decompression"},
    "constexpr_blockwise_shift_scale": {"skip": True, "reason": "constexpr: compile-time blockwise dequantization"},
    "constexpr_lut_to_dense": {"skip": True, "reason": "constexpr: compile-time LUT decompression"},
    "constexpr_lut_to_sparse": {"skip": True, "reason": "constexpr: compile-time LUT sparse decompression"},
    "constexpr_sparse_to_dense": {"skip": True, "reason": "constexpr: compile-time sparse decompression"},
    "constexpr_sparse_blockwise_shift_scale": {"skip": True, "reason": "constexpr: compile-time sparse blockwise dequantization"},

    # --- Ops needing rank >= 3 with channel-dependent params ---
    "batch_norm":             {"build": _build_batch_norm, "dtype": "fp16", "shape": "1x4x8x8"},
    "prelu":                  {"build": _build_prelu, "dtype": "fp16", "shape": "1x4x8x8"},
    "softplus_parametric":    {"build": _build_softplus_parametric, "dtype": "fp16", "shape": "1x4x8x8"},
    "layer_norm":             {"build": _build_layer_norm, "dtype": "fp16", "shape": "1x8x8"},
    "linear":                 {"build": _build_linear, "dtype": "fp16", "shape": "1x8x8"},

    # --- Spatial ops needing rank >= 4 ---
    "batch_to_space":         {"build": _build_batch_to_space, "dtype": "fp16", "shape": "4x1x2x2"},
    "space_to_batch":         {"build": _build_space_to_batch, "dtype": "fp16", "shape": "1x1x8x8"},
    "conv_transpose":         {"build": _build_conv_transpose, "dtype": "fp16", "shape": "1x2x8x8"},
    "crop":                   {"build": _build_crop, "dtype": "fp16", "shape": "1x1x8x8"},
    "crop_resize":            {"skip": True, "reason": "crashes Core ML compiler (segfault) on iOS17+"},
    "pixel_unshuffle":        {"build": _build_pixel_unshuffle, "dtype": "fp16", "shape": "1x1x8x8"},

    # --- Ops needing list/tuple params (not scalars) ---
    "expand_dims":            {"build": _build_expand_dims, "dtype": "fp16", "shape": "8x8"},
    "reshape":                {"build": _build_reshape, "dtype": "fp16", "shape": "8x8"},
    "transpose":              {"build": _build_transpose, "dtype": "fp16", "shape": "8x8"},
    "tile":                   {"build": _build_tile, "dtype": "fp16", "shape": "8x8"},
    "pad":                    {"build": _build_pad, "dtype": "fp16", "shape": "8x8"},
    "split":                  {"build": _build_split, "dtype": "fp16", "shape": "8x8"},
    "slice_by_index":         {"build": _build_slice_by_index, "dtype": "fp16", "shape": "8x8"},
    "slice_by_size":          {"build": _build_slice_by_size, "dtype": "fp16", "shape": "8x8"},
    "slice_update":           {"build": _build_slice_update, "dtype": "fp16", "shape": "8x8"},
    "clip":                   {"build": _build_clip, "dtype": "fp16", "shape": "8x8"},

    # --- Index/scatter ops needing specific shapes ---
    "gather_nd":              {"build": _build_gather_nd, "dtype": "fp16", "shape": "4x4"},
    "scatter":                {"build": _build_scatter, "dtype": "fp16", "shape": "4x4"},
    "scatter_nd":             {"build": _build_scatter_nd, "dtype": "fp16", "shape": "4x4"},
    "one_hot":                {"build": _build_one_hot, "dtype": "int32", "shape": "8"},
    "reverse_sequence":       {"build": _build_reverse_sequence, "dtype": "fp16", "shape": "8x4"},

    # --- Recurrent ops (fp32 on iOS15/16, fp16 on iOS17+) ---
    "gru":                    {"build": _build_gru, "dtype": "auto_recurrent", "shape": "4x1x8"},
    "lstm":                   {"build": _build_lstm, "dtype": "auto_recurrent", "shape": "4x1x8"},
    "rnn":                    {"build": _build_rnn, "dtype": "auto_recurrent", "shape": "4x1x8"},

    # --- Ops with all-const inputs (need dummy dynamic input) ---
    "fill":                   {"build": _build_fill, "dtype": "fp16", "shape": "8x8"},
    "random_bernoulli":       {"build": _build_random_bernoulli, "dtype": "fp32", "shape": "8x8"},
    "random_normal":          {"build": _build_random_normal, "dtype": "fp32", "shape": "8x8"},
    "random_uniform":         {"build": _build_random_uniform, "dtype": "fp32", "shape": "8x8"},
    "range_1d":               {"build": _build_range_1d, "dtype": "fp32", "shape": "8"},

    # --- Multi-output ops ---
    "non_maximum_suppression": {"build": _build_non_maximum_suppression, "dtype": "fp16", "shape": "1x4x4"},

    # --- Ops with changed API across versions ---
    "resize":                 {"skip": True, "reason": "iOS17+ resize requires dynamic shape inference; use resize_bilinear/resize_nearest_neighbor"},
}
