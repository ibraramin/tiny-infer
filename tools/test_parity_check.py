#!/usr/bin/env python3
"""Falsification tests for `parity.py check` (burst-4 gate hardening, R3 carry-over).

Run from projects/deep-flagship/:  python3 tools/test_parity_check.py

Nine cases run the real check() against a temporary copy of results/parity.json, so
the canonical report is never modified. Two cases falsify the non-finite guard with
NaN and Inf aggregate metrics (separate deep copies). The tests would FAIL against
the pre-burst-4 check() that trusted the report's own thresholds block.
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CANONICAL_PATH = ROOT / "results" / "parity.json"

_spec = importlib.util.spec_from_file_location("parity_under_test", HERE / "parity.py")
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


def check_with(report):
    """Run check() with `report` as results/parity.json in an isolated cwd."""
    with tempfile.TemporaryDirectory(prefix="tiny-infer-parity-") as tmp:
        results = Path(tmp) / "results"
        results.mkdir()
        (results / "parity.json").write_text(json.dumps(report), encoding="utf-8")
        previous = os.getcwd()
        err = io.StringIO()
        try:
            os.chdir(tmp)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = parity.check(None)
        finally:
            os.chdir(previous)
    return rc, err.getvalue()


def main():
    canonical = json.loads(CANONICAL_PATH.read_text(encoding="utf-8"))
    failures = []

    rc, err = check_with(canonical)
    if rc != 0:
        failures.append(f"canonical report did not pass: {err.strip()}")

    # The old gate would let a failing metric through by relaxing the report limits.
    relaxed = copy.deepcopy(canonical)
    relaxed["thresholds"]["max_abs_diff"] = 10.0
    relaxed["aggregate"]["worst_max_abs_diff"] = 0.9
    rc, err = check_with(relaxed)
    if rc != 1:
        failures.append("relaxed thresholds + failing metric passed the gate")

    # A stricter (drifted) report must not silently redefine the pre-registered gate either.
    drifted = copy.deepcopy(canonical)
    drifted["thresholds"]["max_abs_diff"] = 0.0001
    rc, err = check_with(drifted)
    if rc != 1:
        failures.append("drifted report thresholds passed the gate")

    # A loosened limit with otherwise-canonical metrics isolates the drift guard:
    # the pre-burst-4 gate would accept 0.0437 <= 10.0, the pinned gate rejects it.
    loose = copy.deepcopy(canonical)
    loose["thresholds"]["max_abs_diff"] = 10.0
    rc, err = check_with(loose)
    if rc != 1:
        failures.append("loosened report threshold passed the gate")

    # Boolean metrics must not pass via Python's bool-as-int coercion.
    boolean_metric = copy.deepcopy(canonical)
    boolean_metric["aggregate"]["worst_max_abs_diff"] = False
    rc, err = check_with(boolean_metric)
    if rc != 1:
        failures.append("boolean aggregate metric passed the gate")

    # Provenance tampering stays a hard failure.
    bad_pin = copy.deepcopy(canonical)
    bad_pin["pinned_llama_commit"] = "0" * 40
    rc, err = check_with(bad_pin)
    if rc != 1:
        failures.append("tampered pinned llama.cpp commit passed the gate")

    # Missing thresholds block must not fall through to an implicit default.
    no_limits = copy.deepcopy(canonical)
    del no_limits["thresholds"]
    rc, err = check_with(no_limits)
    if rc != 1:
        failures.append("report without a thresholds block passed the gate")

    # Non-finite aggregate metrics must be rejected, not compared against a limit.
    # parity.py's guard reports these as "... is not a finite number". Each case
    # mutates only its own deep copy; the canonical report and the cwd-restore
    # path inside check_with() are untouched.
    non_finite_needle = "is not a finite number"
    nan_metric = copy.deepcopy(canonical)
    nan_metric["aggregate"]["worst_max_abs_diff"] = float("nan")
    rc, err = check_with(nan_metric)
    if rc != 1 or non_finite_needle not in err:
        failures.append(
            "NaN aggregate metric was not rejected by the non-finite guard "
            f"(rc={rc}, err={err.strip()!r})"
        )

    inf_metric = copy.deepcopy(canonical)
    inf_metric["aggregate"]["worst_max_abs_diff"] = float("inf")
    rc, err = check_with(inf_metric)
    if rc != 1 or non_finite_needle not in err:
        failures.append(
            "Inf aggregate metric was not rejected by the non-finite guard "
            f"(rc={rc}, err={err.strip()!r})"
        )

    if failures:
        print("PARITY CHECK FALSIFICATION: FAIL")
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("PARITY CHECK FALSIFICATION: PASS (9 cases; canonical + 8 tamper paths)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
