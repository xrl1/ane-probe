"""Convert, compile, and query MLComputePlan."""

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

from .models import PlanEntry
from .target import SHAPES_TO_TRY, device_name


def query_compute_plan(prog, target_version):
    """Convert, compile, and query the compute plan for a MIL program.

    Returns a list of PlanEntry (one per non-const op) or None.
    """
    mlmodel = ct.convert(
        prog,
        source="milinternal",
        convert_to="mlprogram",
        minimum_deployment_target=target_version,
        compute_units=ct.ComputeUnit.ALL,
    )

    compiled_path = mlmodel.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(compiled_path, compute_units=ct.ComputeUnit.ALL)

    program_structure = plan.model_structure.program
    if program_structure is None:
        return None

    main_fn = program_structure.functions.get("main")
    if main_fn is None:
        return None

    results = []
    for op in main_fn.block.operations:
        op_base_name = op.operator_name.split(".")[-1]
        if op_base_name == "const":
            continue

        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)

        if usage is None:
            results.append(PlanEntry(
                op_name_in_plan=op_base_name,
                op_full_name_in_plan=op.operator_name,
                preferred="unknown",
                supported=[],
                cost=None,
            ))
        else:
            results.append(PlanEntry(
                op_name_in_plan=op_base_name,
                op_full_name_in_plan=op.operator_name,
                preferred=device_name(usage.preferred_compute_device),
                supported=[device_name(d) for d in usage.supported_compute_devices],
                cost=cost.weight if cost else None,
            ))

    return results if results else None


def try_build_and_query(op_name, input_plan, target_version):
    """Try building and querying with escalating shapes.

    Returns (list[PlanEntry] | None, shape_used | None).
    """
    from .builder import build_single_op_program

    last_error = None
    for shape in SHAPES_TO_TRY:
        try:
            prog = build_single_op_program(op_name, input_plan, shape, target_version)
            plan_results = query_compute_plan(prog, target_version)
            if plan_results is not None:
                return plan_results, shape
        except Exception as e:
            last_error = e
            continue

    if last_error:
        raise last_error
    return None, None


def find_primary_op(plan_results, op_name):
    """Find the primary op result matching op_name from plan results."""
    if not plan_results:
        return None
    # Exact match first
    for pr in plan_results:
        if pr.op_name_in_plan == op_name:
            return pr
    # Any non-helper op
    for pr in plan_results:
        if pr.op_name_in_plan not in ("cast", "const", "add", "mul", "identity"):
            return pr
    # Fallback to first
    return plan_results[0]
