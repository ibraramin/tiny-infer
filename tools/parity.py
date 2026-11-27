#!/usr/bin/env python3
"""Burst-3 parity analysis for tiny-infer vs pinned llama.cpp f16.

Pure stdlib. Two modes:

  compare  --llama <f> --tiny <f> --tokens <f> --prompts <f> --model <sha>
             --llama-commit <sha> --threads <n> --ctx <n>
             -> writes results/parity.json and results/parity.txt

  check    -> exit 0 only if results/parity.json exists, is non-empty, carries the
              pinned provenance and pre-registered thresholds, and every measured
              metric meets the module constants below (never report-supplied limits).

Thresholds are declared before measurement; they are not fitted to the observed data.
If the measurements do not meet them, that is a real (negative) result: the script
exits non-zero and the ADR's "what would change my mind" clause governs.
"""

import argparse
import json
import math
import os
import sys

# Pre-registered parity criteria (see ADR: logits/sampling-distribution parity).
MAX_ABS_DIFF_LIMIT = 0.05       # largest single logit disagreement
MEAN_KL_LIMIT = 0.01            # mean KL(llama || tiny) over prompts
TOP1_AGREEMENT_REQUIRED = 1.0   # greedy argmax must match on every prompt
TOP5_OVERLAP_MIN = 0.80         # mean top-5 set overlap

# Pinned provenance for THIS benchmark. `check` rejects any report whose pins differ,
# so a re-run with truncated/placeholder hashes cannot silently overwrite canonical
# provenance and still pass the gate. Change these deliberately when re-pinning.
EXPECTED_LLAMA_COMMIT = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
EXPECTED_MODEL_SHA256 = "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc"
EXPECTED_THREADS = 4
EXPECTED_CONTEXT = 512


def read_lines(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def read_matrix(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, ln in enumerate(fh, 1):
            if not ln.strip():
                continue
            try:
                rows.append([float(x) for x in ln.split()])
            except ValueError as exc:
                raise SystemExit(f"{path}:{lineno}: non-float logit: {exc}")
    return rows


def softmax(v):
    m = max(v)
    exps = [math.exp(x - m) for x in v]
    s = sum(exps)
    return [e / s for e in exps]


def top_indices(v, n):
    order = sorted(range(len(v)), key=lambda i: v[i], reverse=True)
    return order[:n]


def kl_divergence(p, q):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * (math.log(pi) - math.log(max(qi, 1e-300)))
    return total


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def compare(args):
    prompts = read_lines(args.prompts)
    tokens_lines = read_lines(args.tokens)
    llama = read_matrix(args.llama)
    tiny = read_matrix(args.tiny)
    n = min(len(prompts), len(tokens_lines), len(llama), len(tiny))
    if n == 0:
        raise SystemExit("no prompt rows found in one or more inputs")
    if len(llama) != len(tiny):
        raise SystemExit(f"logit row count mismatch: llama={len(llama)} tiny={len(tiny)}")
    vocab = len(llama[0])
    if any(len(r) != vocab for r in llama + tiny):
        raise SystemExit("logit rows have inconsistent vocabulary sizes")

    per_prompt = []
    for i in range(n):
        a, b = llama[i], tiny[i]
        diffs = [abs(x - y) for x, y in zip(a, b)]
        sq = sum((x - y) ** 2 for x, y in zip(a, b))
        la, lb = softmax(a), softmax(b)
        ta, tb = top_indices(a, 1), top_indices(b, 1)
        ta5, tb5 = set(top_indices(a, 5)), set(top_indices(b, 5))
        per_prompt.append({
            "index": i,
            "prompt": prompts[i] if i < len(prompts) else "",
            "token_ids": [int(x) for x in tokens_lines[i].split()] if i < len(tokens_lines) else [],
            "max_abs_diff": max(diffs),
            "mean_abs_diff": sum(diffs) / vocab,
            "rmse": math.sqrt(sq / vocab),
            "kl_llama_to_tiny": kl_divergence(la, lb),
            "cosine": cosine(a, b),
            "llama_top1": ta[0],
            "tiny_top1": tb[0],
            "top1_match": ta[0] == tb[0],
            "top5_overlap": len(ta5 & tb5) / 5.0,
        })

    agg = {
        "prompts_compared": n,
        "vocab_size": vocab,
        "worst_max_abs_diff": max(p["max_abs_diff"] for p in per_prompt),
        "mean_abs_diff": sum(p["mean_abs_diff"] for p in per_prompt) / n,
        "mean_kl": sum(p["kl_llama_to_tiny"] for p in per_prompt) / n,
        "mean_cosine": sum(p["cosine"] for p in per_prompt) / n,
        "top1_agreement": sum(1 for p in per_prompt if p["top1_match"]) / n,
        "mean_top5_overlap": sum(p["top5_overlap"] for p in per_prompt) / n,
    }
    passed = (
        agg["worst_max_abs_diff"] <= MAX_ABS_DIFF_LIMIT
        and agg["mean_kl"] <= MEAN_KL_LIMIT
        and agg["top1_agreement"] >= TOP1_AGREEMENT_REQUIRED
        and agg["mean_top5_overlap"] >= TOP5_OVERLAP_MIN
    )
    report = {
        "artifact": "tiny-infer parity vs pinned llama.cpp",
        "engine": "tiny-infer",
        "baseline": "llama.cpp",
        "baseline_quant": "f16 GGUF (qwen2.5-0.5b-instruct-fp16.gguf)",
        "pinned_llama_commit": args.llama_commit,
        "model_sha256": args.model,
        "threads": args.threads,
        "context": args.ctx,
        "throughput": {
            "method": "greedy decode of 32 tokens, first prompt, same threads/quant/context",
            "llama_tok_s": args.llama_tps,
            "tiny_tok_s": args.tiny_tps,
            "tiny_over_llama": (
                args.tiny_tps / args.llama_tps
                if args.llama_tps and args.tiny_tps else None
            ),
            "claim": "no speedup claimed; throughput reported only for transparency",
        },
        "thresholds": {
            "max_abs_diff": MAX_ABS_DIFF_LIMIT,
            "mean_kl": MEAN_KL_LIMIT,
            "top1_agreement": TOP1_AGREEMENT_REQUIRED,
            "top5_overlap": TOP5_OVERLAP_MIN,
        },
        "aggregate": agg,
        "per_prompt": per_prompt,
        "parity_passed": passed,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/parity.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    with open("results/parity.txt", "w", encoding="utf-8") as fh:
        fh.write("tiny-infer vs pinned llama.cpp f16 — logits parity (real measurements)\n")
        fh.write(f"llama.cpp commit : {args.llama_commit}\n")
        fh.write(f"model sha256     : {args.model}\n")
        fh.write(f"model quant      : f16 GGUF\nthreads          : {args.threads}\ncontext          : {args.ctx}\n")
        if args.llama_tps and args.tiny_tps:
            fh.write(f"throughput       : llama {args.llama_tps:.2f} tok/s, "
                     f"tiny {args.tiny_tps:.2f} tok/s "
                     f"(tiny/llama {args.tiny_tps/args.llama_tps:.1%}; no speedup claimed)\n")
        fh.write(f"prompts          : {n}\nvocab            : {vocab}\n\n")
        for k, v in agg.items():
            fh.write(f"{k:26s}: {v}\n")
        fh.write(f"\nparity_passed     : {passed}\n")
        for p in per_prompt:
            fh.write(
                f"  [{p['index']}] {p['prompt']!r}: max_abs={p['max_abs_diff']:.6g} "
                f"KL={p['kl_llama_to_tiny']:.6g} top1_match={p['top1_match']} "
                f"cos={p['cosine']:.6f}\n"
            )
    print(json.dumps({"parity_passed": passed, "aggregate": agg}, indent=2))
    return 0 if passed else 1


def check(args):
    path = "results/parity.json"
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        print(f"CHECK FAIL: {path} missing or empty (no measured numbers)", file=sys.stderr)
        return 1
    with open(path, "r", encoding="utf-8") as fh:
        try:
            report = json.load(fh)
        except json.JSONDecodeError as exc:
            print(f"CHECK FAIL: invalid JSON: {exc}", file=sys.stderr)
            return 1
    # Prove the report carries the EXACT pinned provenance, not merely non-empty fields.
    provenance = [
        ("pinned_llama_commit", EXPECTED_LLAMA_COMMIT, str),
        ("model_sha256", EXPECTED_MODEL_SHA256, str),
        ("threads", EXPECTED_THREADS, int),
        ("context", EXPECTED_CONTEXT, int),
    ]
    for key, expected, typ in provenance:
        value = report.get(key)
        if not isinstance(value, typ) or value != expected:
            print(
                f"CHECK FAIL: {key}={value!r} != pinned {expected!r}",
                file=sys.stderr,
            )
            return 1
    agg = report.get("aggregate", {})
    report_limits = report.get("thresholds", {})
    if not agg or not report_limits:
        print("CHECK FAIL: aggregate metrics / thresholds absent", file=sys.stderr)
        return 1
    # The gate's limits are the pre-registered module constants above, never values
    # supplied by the report under test. A drifted thresholds block is rejected so a
    # tampered report cannot redefine its own pass criteria (burst-4 hardening, R3).
    constants = {
        "max_abs_diff": MAX_ABS_DIFF_LIMIT,
        "mean_kl": MEAN_KL_LIMIT,
        "top1_agreement": TOP1_AGREEMENT_REQUIRED,
        "top5_overlap": TOP5_OVERLAP_MIN,
    }
    if report_limits != constants:
        print(
            f"CHECK FAIL: report thresholds {report_limits!r} != pre-registered {constants!r}",
            file=sys.stderr,
        )
        return 1
    checks = [
        ("worst_max_abs_diff", "max_abs_diff"),
        ("mean_kl", "mean_kl"),
        ("top1_agreement", "top1_agreement"),
        ("mean_top5_overlap", "top5_overlap"),
    ]
    failures = []
    for key, limit_key in checks:
        if key not in agg:
            failures.append(f"missing {key}")
            continue
        value, limit = agg[key], constants[limit_key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"{key}={value!r} is not a finite number")
            continue
        op = (lambda a, b: a >= b) if key in ("top1_agreement", "mean_top5_overlap") else (lambda a, b: a <= b)
        if not op(value, limit):
            failures.append(f"{key}={value} vs pre-registered limit {limit}")
    if failures:
        print("CHECK FAIL (real measured parity did not meet pre-registered criteria):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    if not report.get("parity_passed"):
        print("CHECK FAIL: report parity_passed is false", file=sys.stderr)
        return 1
    print(
        "CHECK PASS: real parity numbers present; "
        f"max_abs={agg['worst_max_abs_diff']:.6g}, mean_KL={agg['mean_kl']:.6g}, "
        f"top1={agg['top1_agreement']}"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--llama", required=True)
    c.add_argument("--tiny", required=True)
    c.add_argument("--tokens", required=True)
    c.add_argument("--prompts", required=True)
    c.add_argument("--model", required=True, help="sha256 of the GGUF file")
    c.add_argument("--llama-commit", required=True)
    c.add_argument("--threads", required=True, type=int)
    c.add_argument("--ctx", required=True, type=int)
    c.add_argument("--llama-tps", type=float, default=None)
    c.add_argument("--tiny-tps", type=float, default=None)
    c.set_defaults(fn=compare)
    k = sub.add_parser("check")
    k.set_defaults(fn=check)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
