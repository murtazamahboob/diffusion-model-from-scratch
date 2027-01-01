"""Tests for the CLI and the seeded benchmark (slow: trains models)."""

import json
import subprocess
import sys

import numpy as np

from diffmodel.benchmark import run_benchmark


def test_benchmark_all_gates_pass():
    results = run_benchmark()
    assert results["all_passed"], json.dumps(results["gates"], indent=2)


def test_cli_help_and_benchmark_entrypoint():
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.abspath("src")
    out = subprocess.run(
        [sys.executable, "-m", "diffmodel", "--help"],
        capture_output=True, text=True, cwd=".", env=env)
    assert out.returncode == 0
    assert "demo" in out.stdout and "benchmark" in out.stdout
