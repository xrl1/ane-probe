"""CLI entry point: python -m ane_probe [scan|check]."""

import argparse
import os
import sys

import coremltools as ct

from .scanner import check_op, scan_all_ops
from .output import format_check_result, print_summary, write_csv
from .target import detect_target_version, get_chip_name, get_os_label


def _parse_param_value(value_str):
    """Parse a --param value string to a Python numeric type."""
    try:
        if "." in value_str or "e" in value_str.lower():
            return float(value_str)
        return int(value_str)
    except ValueError:
        return value_str


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ane-probe",
        description="ANE Probe — discover ANE support for Core ML MIL operations",
    )
    subparsers = parser.add_subparsers(dest="command")

    # scan subcommand
    scan_parser = subparsers.add_parser("scan", help="Scan all ops for ANE support")
    scan_parser.add_argument("--csv", default=None,
                             help="CSV output path (default: results/<target>/<os_version>/<ct_version>/ane_support_results.csv)")

    # check subcommand
    check_parser = subparsers.add_parser("check", help="Check a single op for ANE support")
    check_parser.add_argument("op_name", help="MIL operation name (e.g., add, batch_norm)")
    check_parser.add_argument("--shape", type=str, default=None,
                              help="Input shape as comma-separated ints (e.g., 1,3,224,224)")
    check_parser.add_argument("--dtype", type=str, default=None,
                              help="Input dtype (e.g., fp16, fp32, int32)")
    check_parser.add_argument("--param", nargs=2, action="append", metavar=("KEY", "VALUE"),
                              help="Extra op parameter (can be repeated)")

    args = parser.parse_args(argv)

    # Default to scan if no subcommand given
    if args.command is None:
        args.command = "scan"
        args.csv = None

    if args.command == "scan":
        tv, messages = detect_target_version()
        for msg in messages:
            print(msg)

        # Build default CSV path: results/<chip>/<os_label>/<ct_version>/ane_support_results.csv
        if args.csv is None:
            chip = get_chip_name()
            os_label = get_os_label()
            ct_version = f"coremltools_v{ct.__version__}"
            csv_path = os.path.join("results", chip, os_label, ct_version, "ane_support_results.csv")
        else:
            csv_path = args.csv

        print("ANE Probe — Operation Compatibility Scanner")
        print(f"Target: {tv}")
        print(f"coremltools version: {ct.__version__}")
        print("=" * 70)

        results, _, _ = scan_all_ops(target_version=tv)
        print_summary(results)
        write_csv(results, csv_path)

    elif args.command == "check":
        shape = None
        if args.shape:
            shape = tuple(int(s) for s in args.shape.split(","))

        op_kwargs = {}
        if args.param:
            for key, value in args.param:
                op_kwargs[key] = _parse_param_value(value)

        result = check_op(
            args.op_name,
            shape=shape,
            dtype=args.dtype,
            **op_kwargs,
        )
        print(format_check_result(result))

        # Exit with non-zero status if the op check failed
        if result.status in ("error", "no_plan"):
            sys.exit(1)


if __name__ == "__main__":
    main()
