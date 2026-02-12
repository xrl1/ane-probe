# ANE Probe

Apple's Neural Engine (ANE) can dramatically accelerate ML inference on Apple Silicon, but Apple doesn't document which operations actually run on it. Models that hit unsupported ops silently fall back to CPU or GPU, and there's no public reference for what the ANE supports across hardware and macOS versions.

ANE Probe fills that gap. It builds tiny single-op Core ML models and queries [`MLComputePlan`](https://developer.apple.com/documentation/coreml/mlcomputeplan) to reveal exactly which [MIL](https://apple.github.io/coremltools/docs-guides/source/model-intermediate-language.html) operations are supported by each compute device (CPU, GPU, ANE) — so AI engineers can make informed decisions when optimizing models for Apple Silicon.

## Single Operation Example

```bash
$ python -m ane_probe check add --shape 1,3,224,224 --dtype fp16
Running MIL frontend_milinternal pipeline: 0 passes [00:00, ? passes/s]
Running MIL default pipeline: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 95/95 [00:00<00:00, 15273.06 passes/s]
Running MIL backend_mlprogram pipeline: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 12/12 [00:00<00:00, 42762.66 passes/s]
Op:        add
Status:    ok
Preferred: CPU
Supported: [CPU,GPU,ANE]
Shape:     1x3x224x224
Dtype:     fp16
Op (plan): ios18.add
Cost:      1.0
ANE:       YES (supported, preferred=CPU)
```

## How it works

For each MIL operation, the probe:

1. Inspects the op's `input_spec` to determine required inputs and dtypes
2. Builds a minimal MIL program containing just that op
3. Converts to an ML Program via `coremltools.convert()`
4. Compiles and queries `MLComputePlan` for device placement
5. Reports which compute devices (CPU, GPU, ANE) support the op

Some ops need special input configurations (e.g., `batch_norm` requires channel-dependent parameters, `lstm` needs weight matrices). These are handled by per-op overrides in `ane_probe/overrides.py`.

### CPU preference
Usually, Core ML chooses the ANE over the CPU whenever possible, but because this tool creates 1-op models, the framework accounts for the overhead of moving data to the ANE hardware. For a single operation, the cost of data transfer often outweighs the compute savings, causing it to default to CPU. In a full model where data stays on the ANE resident memory between layers, the ANE will typically be the preferred device.

### Float16
I chose FP16 dtype as the default because the ANE is a native FP16 engine. While Apple Silicon CPUs handle FP32 comfortably, the ANE hardware is architecturally optimized for half-precision.

## Full Scan Results

Scan results are organized by chip, OS, and coremltools version:

```
results/
    M3_Max/
        macOS_26.2/
            coremltools_v9.0/
                ane_support_results.csv
```

Browse the `results/` folder to see what's already been tested.

## Package structure

```
ane_probe/
    __init__.py     # Public API: check_op, scan_all_ops, OpResult
    __main__.py     # CLI entry point
    models.py       # OpResult and PlanEntry dataclasses
    target.py       # Target detection, constants, type helpers
    builder.py      # Generic op classification and program building
    overrides.py    # Per-op build functions and OP_OVERRIDES registry
    query.py        # MLComputePlan query logic
    scanner.py      # check_op() and scan_all_ops()
    output.py       # Summary, CSV, and CLI formatting
```

## Requirements

- macOS with Apple Silicon (M1+)
- Python 3.10+
- [coremltools](https://github.com/apple/coremltools) (pip install)

## Setup

```bash
git clone https://github.com/<owner>/ANE-probe.git
cd ANE-probe
python -m venv .venv
source .venv/bin/activate
pip install coremltools numpy
```

## Usage

### Full scan

Scan all registered MIL ops and write results to CSV:

```bash
python -m ane_probe scan
```

Results are saved automatically to `results/<chip>/<os>/<coremltools>/ane_support_results.csv`. You can override the path:

```bash
python -m ane_probe scan --csv custom_path.csv
```

### Check a single op

Query ANE support for a specific operation with custom shape, dtype, and parameters:

```bash
python -m ane_probe check add
python -m ane_probe check add --shape 1,3,224,224 --dtype fp16
python -m ane_probe check clip --shape 8,8 --param alpha -1.0 --param beta 1.0
python -m ane_probe check gather --shape 1,8,224 --dtype fp16 --param axis 1
python -m ane_probe check batch_norm
```

### Python API

```python
from ane_probe import check_op, scan_all_ops, OpResult

# Check a single op
result = check_op("add", shape=(1, 3, 224, 224), dtype="fp16")
print(result.status)     # "ok"
print(result.preferred)  # "CPU"
print(result.supported)  # "CPU,GPU,ANE"

# Full scan
results, target_version, messages = scan_all_ops()
```

## Limitations

- `--shape` applies the same shape to all dynamic inputs. Ops with multiple inputs of different shapes (e.g., `gather` data vs indices) use the provided shape for the primary input and generate constants for the rest.
- Some ops are skipped: constexpr ops (compile-time only), ops requiring list/tuple/state inputs, and ops that crash the Core ML compiler.
- Compute plan results reflect the compiler's static analysis. Actual runtime behavior may vary with model context and input sizes.

## Contributing

Contributions are welcome! If you have an Apple Silicon Mac, run a scan and open a PR with the results.

1. Clone the repo and set up the environment (see [Setup](#setup))
2. Run a full scan: `python -m ane_probe scan`
3. Commit the generated CSV under `results/` and open a PR
