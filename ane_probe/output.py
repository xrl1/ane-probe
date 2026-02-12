"""Output formatting: summary, CSV, and single-op result display."""

import csv
import os


def print_summary(results):
    """Print a summary table of scan results."""
    ok = [r for r in results if r.status == "ok"]
    ane_ops = [r for r in ok if "ANE" in r.supported]
    no_ane = [r for r in ok if "ANE" not in r.supported]
    skipped = [r for r in results if r.status == "skipped"]
    errors = [r for r in results if r.status == "error"]
    no_plan = [r for r in results if r.status == "no_plan"]

    print("\n" + "=" * 70)
    print("ANE PROBE RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total ops:       {len(results)}")
    print(f"  Tested:        {len(ok)}")
    print(f"    ANE support: {len(ane_ops)}")
    print(f"    No ANE:      {len(no_ane)}")
    print(f"  Skipped:       {len(skipped)}")
    print(f"  Errors:        {len(errors)}")
    print(f"  No plan:       {len(no_plan)}")

    if ane_ops:
        print(f"\n--- ANE-supported ops ({len(ane_ops)}) ---")
        for r in sorted(ane_ops, key=lambda x: x.op_name):
            pref = r.preferred
            marker = "*" if pref == "ANE" else " "
            print(f"  {marker} {r.op_name:<30} preferred={pref:<4} dtype={r.dtype:<6} shape={r.shape:<12} supported=[{r.supported}]")
        print(f"  (* = ANE is preferred device)")

    if no_ane:
        print(f"\n--- No ANE support ({len(no_ane)}) ---")
        for r in sorted(no_ane, key=lambda x: x.op_name):
            print(f"  {r.op_name:<30} preferred={r.preferred:<4} dtype={r.dtype:<6} shape={r.shape:<12} supported=[{r.supported}]")

    if errors:
        print(f"\n--- Errors ({len(errors)}) ---")
        for r in sorted(errors, key=lambda x: x.op_name):
            print(f"  {r.op_name:<30} {r.reason[:60]}")

    if skipped:
        print(f"\n--- Skipped ({len(skipped)}) ---")
        for r in sorted(skipped, key=lambda x: x.op_name):
            print(f"  {r.op_name:<30} {r.reason[:60]}")


def write_csv(results, filename="ane_support_results.csv"):
    """Write scan results to a CSV file, creating parent directories if needed."""
    os.makedirs(os.path.dirname(filename), exist_ok=True) if os.path.dirname(filename) else None
    fieldnames = [
        "op_name", "status", "preferred", "supported",
        "op_in_plan", "cost", "shape", "dtype", "reason",
    ]
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_csv_dict())
    print(f"\nResults written to {filename}")


def format_check_result(result):
    """Format a single OpResult for CLI display."""
    lines = []
    lines.append(f"Op:        {result.op_name}")
    lines.append(f"Status:    {result.status}")

    if result.status == "ok":
        lines.append(f"Preferred: {result.preferred}")
        lines.append(f"Supported: [{result.supported}]")
        if result.shape:
            lines.append(f"Shape:     {result.shape}")
        if result.dtype:
            lines.append(f"Dtype:     {result.dtype}")
        if result.op_in_plan:
            lines.append(f"Op (plan): {result.op_in_plan}")
        if result.cost != "":
            lines.append(f"Cost:      {result.cost}")

        if "ANE" in result.supported:
            if result.preferred == "ANE":
                lines.append("ANE:       YES (preferred)")
            else:
                lines.append(f"ANE:       YES (supported, preferred={result.preferred})")
        else:
            lines.append("ANE:       NO")
    elif result.status == "skipped":
        lines.append(f"Reason:    {result.reason}")
    elif result.status == "error":
        lines.append(f"Error:     {result.reason}")
        if result.shape:
            lines.append(f"Shape:     {result.shape}")
        if result.dtype:
            lines.append(f"Dtype:     {result.dtype}")
    elif result.status == "no_plan":
        lines.append(f"Reason:    {result.reason}")
        if result.shape:
            lines.append(f"Shape:     {result.shape}")
        if result.dtype:
            lines.append(f"Dtype:     {result.dtype}")

    return "\n".join(lines)
