"""Target detection, constants, and type helpers."""

import platform
import subprocess

import numpy as np

from coremltools.converters.mil._deployment_compatibility import AvailableTarget as target
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.ops.registry import SSAOpRegistry
from coremltools.models.compute_device import (
    MLCPUComputeDevice,
    MLGPUComputeDevice,
    MLNeuralEngineComputeDevice,
)

# Shapes to try in order (escalating rank) for the generic path
SHAPES_TO_TRY = [
    (8, 8),        # rank 2
    (1, 8, 8),     # rank 3
    (1, 1, 8, 8),  # rank 4
]

# Map MIL types to numpy dtypes
TYPE_TO_NP = {
    types.fp16: np.float16,
    types.fp32: np.float32,
    types.fp64: np.float64,
    types.int8: np.int8,
    types.int16: np.int16,
    types.int32: np.int32,
    types.int64: np.int64,
    types.uint8: np.uint8,
    types.uint16: np.uint16,
    types.uint32: np.uint32,
    types.uint64: np.uint64,
    types.bool: bool,
}

# Preferred dtype order when fp16 is not available
DTYPE_PREFERENCE = [
    types.fp16, types.fp32, types.fp64,
    types.int32, types.int16, types.int8, types.int64,
    types.uint8, types.uint16, types.uint32, types.uint64,
    types.bool,
]


def _count_ops_for_target(t):
    """Count how many ops are registered for a given target."""
    return sum(1 for _, versions in SSAOpRegistry.core_ops.items() if t in versions)


def detect_target_version():
    """Auto-detect the best AvailableTarget for the current macOS version.

    Returns (target, messages: list[str]) instead of printing directly.
    """
    messages = []
    mac_ver = platform.mac_ver()[0]
    if not mac_ver:
        messages.append("WARNING: Could not detect macOS version, defaulting to iOS18")
        return target.iOS18, messages

    major = int(mac_ver.split(".")[0])

    mapping = [
        (26, "macOS26"),
        (15, "macOS15"),
        (14, "macOS14"),
        (13, "macOS13"),
        (12, "macOS12"),
        (11, "macOS11"),
        (10, "macOS10_15"),
    ]

    for min_ver, target_name in mapping:
        if major >= min_ver and hasattr(target, target_name):
            detected = getattr(target, target_name)
            op_count = _count_ops_for_target(detected)
            if op_count > 0:
                messages.append(
                    f"Detected macOS {mac_ver} -> target {target_name} "
                    f"(spec version {int(detected)}, {op_count} ops)"
                )
                return detected, messages
            else:
                messages.append(
                    f"Detected macOS {mac_ver} -> target {target_name} "
                    f"has 0 registered ops, trying older target..."
                )

    fallback_targets = [
        ("iOS18", "iOS18"), ("iOS17", "iOS17"), ("iOS16", "iOS16"),
        ("iOS15", "iOS15"), ("iOS14", "iOS14"), ("iOS13", "iOS13"),
    ]
    for name, attr in fallback_targets:
        if hasattr(target, attr):
            t = getattr(target, attr)
            op_count = _count_ops_for_target(t)
            if op_count > 0:
                messages.append(
                    f"Falling back to target {name} "
                    f"(spec version {int(t)}, {op_count} ops)"
                )
                return t, messages

    messages.append("WARNING: No target with ops found, defaulting to iOS18")
    return target.iOS18, messages


def get_target_name(tv):
    """Return the human-readable name for an AvailableTarget (e.g., 'macOS26').

    Prefers macOS names over iOS names when both map to the same value.
    """
    fallback = None
    for name in sorted(dir(target)):
        if name.startswith("_"):
            continue
        if getattr(target, name) == tv:
            if name.startswith("macOS"):
                return name
            if fallback is None:
                fallback = name
    return fallback or str(tv)


def get_os_label():
    """Return a folder-friendly OS label (e.g., 'macOS_26.2')."""
    mac_ver = platform.mac_ver()[0]
    return f"macOS_{mac_ver}" if mac_ver else "unknown"


def get_chip_name():
    """Return the Apple Silicon chip name (e.g., 'M3_Max')."""
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
        ).strip()
        # "Apple M3 Max" -> "M3_Max"
        name = brand.removeprefix("Apple").strip()
        return name.replace(" ", "_")
    except Exception:
        return "unknown"


def enumerate_ops(target_version):
    """Return dict of {op_name: op_class} for the given deployment target."""
    result = {}
    for op_name, versions in SSAOpRegistry.core_ops.items():
        if target_version in versions:
            result[op_name] = versions[target_version]
    return result


def resolve_type_domain(input_type, op_class):
    """Resolve the actual type tuple for a TensorInputType."""
    from coremltools.converters.mil.mil.input_type import TensorInputType

    if not isinstance(input_type, TensorInputType):
        return ()
    if input_type.type_domain:
        return input_type.type_domain
    if input_type.type_domain_id and hasattr(op_class, "type_domains"):
        return op_class.type_domains.get(input_type.type_domain_id, ())
    return ()


def pick_dtype(domain):
    """Pick the best dtype from a type domain, preferring fp16."""
    if not domain:
        return types.fp16
    for dt in DTYPE_PREFERENCE:
        if dt in domain:
            return dt
    return domain[0]


def is_float_type(dt):
    return dt in (types.fp16, types.fp32, types.fp64)


def is_int_type(dt):
    return dt in (types.int8, types.int16, types.int32, types.int64,
                  types.uint8, types.uint16, types.uint32, types.uint64)


def device_name(device):
    """Map an MLComputeDevice instance to a human-readable string."""
    if isinstance(device, MLNeuralEngineComputeDevice):
        return "ANE"
    elif isinstance(device, MLGPUComputeDevice):
        return "GPU"
    elif isinstance(device, MLCPUComputeDevice):
        return "CPU"
    return "unknown"
