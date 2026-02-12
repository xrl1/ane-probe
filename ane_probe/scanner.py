"""Core scanning logic: check_op and scan_all_ops."""

from coremltools.converters.mil._deployment_compatibility import AvailableTarget as target
from coremltools.converters.mil.mil.types.type_mapping import builtin_to_string

from .models import OpResult
from .target import SHAPES_TO_TRY, detect_target_version, enumerate_ops
from .builder import build_single_op_program, classify_op
from .overrides import OP_OVERRIDES
from .query import find_primary_op, query_compute_plan, try_build_and_query


def _resolve_target(target_version):
    """Resolve target version, auto-detecting if None. Returns (tv, messages)."""
    if target_version is not None:
        return target_version, []
    return detect_target_version()


def check_op(op_name, shape=None, dtype=None, target_version=None, **op_kwargs):
    """Check a single op with optional custom shape/dtype/params.

    Args:
        op_name: MIL operation name (e.g., "add", "batch_norm").
        shape: Optional tuple of ints for the input shape.
        dtype: Optional dtype string (e.g., "fp16", "fp32").
        target_version: Optional AvailableTarget. Auto-detected if None.
        **op_kwargs: Extra keyword arguments passed to the op builder.

    Returns:
        OpResult with the ANE support information.
    """
    tv, _ = _resolve_target(target_version)
    has_custom_params = shape is not None or dtype is not None or op_kwargs

    # Resolve dtype string to MIL type
    mil_dtype = None
    if dtype is not None:
        from coremltools.converters.mil.mil import types
        dtype_map = {
            "fp16": types.fp16, "fp32": types.fp32, "fp64": types.fp64,
            "int8": types.int8, "int16": types.int16, "int32": types.int32,
            "int64": types.int64, "uint8": types.uint8, "uint16": types.uint16,
            "uint32": types.uint32, "uint64": types.uint64, "bool": types.bool,
        }
        mil_dtype = dtype_map.get(dtype)
        if mil_dtype is None:
            return OpResult.error(op_name, f"unknown dtype: {dtype}")

    override = OP_OVERRIDES.get(op_name)

    # Check if this op is even registered
    ops = enumerate_ops(tv)
    if op_name not in ops:
        return OpResult.error(op_name, f"op '{op_name}' not found for target {tv}")

    op_class = ops[op_name]

    # Skip overrides (only when no custom params)
    if override and override.get("skip") and not has_custom_params:
        return OpResult.skipped(op_name, override["reason"])

    # Override build path (only when no custom params)
    if override and "build" in override and not has_custom_params:
        dtype_str = override["dtype"]
        shape_str = override["shape"]
        if dtype_str == "auto_recurrent":
            dtype_str = "fp16" if tv >= target.iOS17 else "fp32"
        try:
            prog = override["build"](tv)
            plan_results = query_compute_plan(prog, tv)
            if plan_results:
                primary = find_primary_op(plan_results, op_name)
                if primary:
                    return OpResult.ok(op_name, primary, shape=shape_str, dtype=dtype_str)
                return OpResult.no_plan(op_name, "no ops found in compute plan",
                                        shape=shape_str, dtype=dtype_str)
            return OpResult.no_plan(op_name, "compute plan returned None",
                                    shape=shape_str, dtype=dtype_str)
        except Exception as e:
            error_msg = str(e).replace("\n", " ")[:200]
            return OpResult.error(op_name, error_msg, shape=shape_str, dtype=dtype_str)

    # Generic path (also used when custom params are provided)
    classification = classify_op(op_name, op_class)
    if classification[0] == "skip":
        if has_custom_params:
            # User explicitly requested this op with params — try anyway if there's
            # an override builder we can fall back to
            if override and "build" in override:
                dtype_str = override["dtype"]
                shape_str = override["shape"]
                if dtype_str == "auto_recurrent":
                    dtype_str = "fp16" if tv >= target.iOS17 else "fp32"
                try:
                    prog = override["build"](tv)
                    plan_results = query_compute_plan(prog, tv)
                    if plan_results:
                        primary = find_primary_op(plan_results, op_name)
                        if primary:
                            return OpResult.ok(op_name, primary, shape=shape_str, dtype=dtype_str)
                    return OpResult.no_plan(op_name, "compute plan returned None",
                                            shape=shape_str, dtype=dtype_str)
                except Exception as e:
                    error_msg = str(e).replace("\n", " ")[:200]
                    return OpResult.error(op_name, error_msg, shape=shape_str, dtype=dtype_str)
            return OpResult.skipped(op_name, classification[1])
        return OpResult.skipped(op_name, classification[1])

    _, input_plan = classification

    # Apply custom dtype if provided
    if mil_dtype is not None:
        for entry in input_plan:
            if entry["role"] == "dynamic":
                entry["dtype"] = mil_dtype

    primary_dtype = next(
        (e["dtype"] for e in input_plan if e["role"] == "dynamic"),
        None,
    )
    try:
        dtype_str = builtin_to_string(primary_dtype) if primary_dtype else (dtype or "")
    except (KeyError, TypeError):
        dtype_str = str(primary_dtype) if primary_dtype else (dtype or "")

    # Custom shape: try only that shape
    if shape is not None:
        shape_str = "x".join(str(s) for s in shape)
        try:
            prog = build_single_op_program(op_name, input_plan, shape, tv, **op_kwargs)
            plan_results = query_compute_plan(prog, tv)
            if plan_results:
                primary = find_primary_op(plan_results, op_name)
                if primary:
                    return OpResult.ok(op_name, primary, shape=shape_str, dtype=dtype_str)
                return OpResult.no_plan(op_name, "no ops found in compute plan",
                                        shape=shape_str, dtype=dtype_str)
            return OpResult.no_plan(op_name, "compute plan returned None",
                                    shape=shape_str, dtype=dtype_str)
        except Exception as e:
            error_msg = str(e).replace("\n", " ")[:200]
            return OpResult.error(op_name, error_msg, shape=shape_str, dtype=dtype_str)

    # Default: try escalating shapes
    try:
        plan_results, shape_used = try_build_and_query(op_name, input_plan, tv)
        if plan_results:
            primary = find_primary_op(plan_results, op_name)
            if primary:
                shape_str = "x".join(str(s) for s in shape_used) if shape_used else ""
                return OpResult.ok(op_name, primary, shape=shape_str, dtype=dtype_str)
            return OpResult.no_plan(op_name, "no ops found in compute plan", dtype=dtype_str)
        return OpResult.no_plan(op_name, "all shapes returned None", dtype=dtype_str)
    except Exception as e:
        error_msg = str(e).replace("\n", " ")[:200]
        return OpResult.error(op_name, error_msg, dtype=dtype_str)


def scan_all_ops(target_version=None):
    """Scan all registered ops. Auto-detects target if None.

    Returns (list[OpResult], target_version, messages).
    """
    tv, messages = _resolve_target(target_version)
    for msg in messages:
        print(msg)

    ops = enumerate_ops(tv)
    results = []

    total = len(ops)
    for idx, (op_name, op_class) in enumerate(sorted(ops.items()), 1):
        print(f"[{idx}/{total}] {op_name}... ", end="", flush=True)

        result = check_op(op_name, target_version=tv)

        if result.status == "skipped":
            print(f"SKIP ({result.reason})")
        elif result.status == "error":
            print(f"ERROR ({result.reason})")
        elif result.status == "no_plan":
            print(f"NO_PLAN ({result.reason})")
        elif result.status == "ok":
            print(f"OK [{result.shape}] -> preferred={result.preferred}, supported=[{result.supported}]")

        results.append(result)

    return results, tv, messages
