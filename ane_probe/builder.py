"""Generic op classification and program building."""

import numpy as np

from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types
from coremltools.converters.mil.mil.input_type import (
    InternalInputType,
    ListInputType,
    ListOrTensorOrDictInputType,
    PyFunctionInputType,
    StateInputType,
    TensorInputType,
    TupleInputType,
)

from .target import (
    TYPE_TO_NP,
    is_float_type,
    is_int_type,
    pick_dtype,
    resolve_type_domain,
)


def make_prog(func_inputs, body_fn, tv):
    """Helper to build a Program from input placeholders and a body function."""
    with Function(func_inputs, opset_version=tv) as ssa_fun:
        result = body_fn(ssa_fun)
        outputs = list(result) if isinstance(result, (list, tuple)) else [result]
        ssa_fun.set_outputs(outputs)
    prog = Program()
    prog.add_function("main", ssa_fun)
    return prog


def classify_op(op_name, op_class):
    """Inspect an op's input_spec and determine how to test it.

    Returns:
        ("testable", input_plan) or ("skip", reason)
    """
    if not hasattr(op_class, "input_spec") or op_class.input_spec is None:
        return ("skip", "no input_spec")

    input_types = op_class.input_spec.input_types

    input_plan = []
    has_dynamic_input = False
    primary_dtype = None
    primary_domain_id = None

    for inp_name, inp_type in input_types.items():
        if inp_name.startswith("_"):
            if isinstance(inp_type, (InternalInputType, PyFunctionInputType)):
                if not inp_type.optional:
                    return ("skip", f"required internal input: {inp_name}")
            continue

        for bad_type, label in [
            (PyFunctionInputType, "PyFunction"),
            (StateInputType, "State"),
            (ListInputType, "List"),
            (TupleInputType, "Tuple"),
            (ListOrTensorOrDictInputType, "ListOrTensorOrDict"),
            (InternalInputType, "Internal"),
        ]:
            if isinstance(inp_type, bad_type):
                if not inp_type.optional:
                    return ("skip", f"required {label} input: {inp_name}")
                break
        else:
            pass

        if not isinstance(inp_type, TensorInputType):
            continue

        if inp_type.optional:
            continue

        domain = resolve_type_domain(inp_type, op_class)
        domain_id = inp_type.type_domain_id if hasattr(inp_type, "type_domain_id") else None

        if domain and types.str in domain and len(domain) == 1:
            if op_name == "cast" and inp_name == "dtype":
                input_plan.append({
                    "name": inp_name, "role": "const_str", "dtype": types.str,
                    "domain_id": None, "str_value": "fp16",
                })
                continue
            return ("skip", f"required string input: {inp_name}")

        chosen_dtype = pick_dtype(domain)

        if chosen_dtype == types.bool:
            if not has_dynamic_input:
                return ("skip", "primary input is bool-only")
            input_plan.append({
                "name": inp_name, "role": "const_scalar", "dtype": types.bool,
                "domain_id": domain_id,
            })
            continue

        if inp_type.const:
            input_plan.append({
                "name": inp_name, "role": "const_scalar", "dtype": chosen_dtype,
                "domain_id": domain_id,
            })
        elif not has_dynamic_input:
            primary_dtype = chosen_dtype
            primary_domain_id = domain_id
            input_plan.append({
                "name": inp_name, "role": "dynamic", "dtype": chosen_dtype,
                "domain_id": domain_id,
            })
            has_dynamic_input = True
        else:
            dt = chosen_dtype
            if domain_id and domain_id == primary_domain_id and primary_dtype:
                dt = primary_dtype
            input_plan.append({
                "name": inp_name, "role": "const_tensor", "dtype": dt,
                "domain_id": domain_id,
            })

    if not input_plan:
        return ("skip", "no required inputs found")

    if not has_dynamic_input:
        for entry in input_plan:
            if entry["role"] in ("const_tensor", "const_scalar") and is_float_type(entry["dtype"]):
                entry["role"] = "dynamic"
                primary_dtype = entry["dtype"]
                has_dynamic_input = True
                break
        if not has_dynamic_input:
            for entry in input_plan:
                if entry["role"] in ("const_tensor", "const_scalar") and is_int_type(entry["dtype"]):
                    entry["role"] = "dynamic"
                    primary_dtype = entry["dtype"]
                    has_dynamic_input = True
                    break

    if not has_dynamic_input:
        return ("skip", "no suitable input for dynamic placeholder")

    return ("testable", input_plan)


def make_value(role, dtype, shape):
    """Generate a numpy value or Python scalar for the given role/dtype/shape."""
    np_dtype = TYPE_TO_NP.get(dtype, np.float16)

    if role == "dynamic":
        return None
    elif role == "const_scalar":
        if dtype == types.bool:
            return True
        elif is_int_type(dtype):
            return 1
        else:
            return np_dtype(0.5)
    elif role == "const_tensor":
        if is_int_type(dtype):
            return np.random.randint(0, min(shape[-1], 4), size=shape).astype(np_dtype)
        elif dtype == types.bool:
            return np.ones(shape, dtype=bool)
        else:
            return np.random.randn(*shape).astype(np_dtype)
    elif role == "const_str":
        return None
    return None


def build_single_op_program(op_name, input_plan, shape, target_version, **extra_kwargs):
    """Build a MIL program containing a single operation with the given shape."""
    dynamic_entries = [e for e in input_plan if e["role"] == "dynamic"]

    func_inputs = {}
    for i, entry in enumerate(dynamic_entries):
        mil_dtype = entry["dtype"]
        func_inputs[f"input_{i}"] = mb.placeholder(shape=shape, dtype=mil_dtype)

    with Function(func_inputs, opset_version=target_version) as ssa_fun:
        kwargs = {}
        dyn_idx = 0
        for entry in input_plan:
            name = entry["name"]
            role = entry["role"]
            dtype = entry["dtype"]

            if role == "dynamic":
                kwargs[name] = ssa_fun.inputs[f"input_{dyn_idx}"]
                dyn_idx += 1
            elif role == "const_str":
                kwargs[name] = entry.get("str_value", "fp16")
            elif role == "const_scalar":
                kwargs[name] = make_value("const_scalar", dtype, shape)
            elif role == "const_tensor":
                kwargs[name] = make_value("const_tensor", dtype, shape)

        # Merge extra_kwargs, casting floats to match the primary dynamic dtype
        # but preserving ints as-is (for params like axis, batch_dims, etc.)
        if extra_kwargs:
            primary_dtype = next(
                (e["dtype"] for e in input_plan if e["role"] == "dynamic"), None
            )
            np_dt = TYPE_TO_NP.get(primary_dtype, np.float16) if primary_dtype else np.float16
            for k, v in extra_kwargs.items():
                if isinstance(v, float):
                    kwargs[k] = np_dt(v)
                else:
                    kwargs[k] = v

        result = getattr(mb, op_name)(**kwargs)

        if isinstance(result, (list, tuple)):
            ssa_fun.set_outputs(list(result))
        else:
            ssa_fun.set_outputs([result])

    prog = Program()
    prog.add_function("main", ssa_fun)
    return prog
