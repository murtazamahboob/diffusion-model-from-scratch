"""Command-line interface: ``diffmodel demo`` / ``diffmodel benchmark``."""

from __future__ import annotations

import argparse
import json
import sys

from .benchmark import run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diffmodel",
        description="Diffusion Model from Scratch — DDPM in pure NumPy.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="run the full demo (trains 4 models)")
    p_demo.add_argument("--out", default="outputs/demo_report.json",
                        help="where to write the demo report JSON")
    sub.add_parser("benchmark", help="run the seeded correctness benchmark")

    args = parser.parse_args(argv)
    if args.command == "demo":
        from .demo import run_demo  # local import: demo pulls in data/model
        report = run_demo()
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.out}")
        return 0
    if args.command == "benchmark":
        results = run_benchmark()
        for name, gate in results["gates"].items():
            status = "PASS" if gate["passed"] else "FAIL"
            detail = {k: v for k, v in gate.items() if k != "passed"}
            print(f"[{status}] {name}: {detail}")
        print("ALL PASSED" if results["all_passed"] else "SOME GATES FAILED")
        return 0 if results["all_passed"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
