#!/usr/bin/env python3
"""Independent tokenizer verification for tiny-infer (Rust-lane carry-over).

The burst-3 parity harness fed BOTH engines identical token ids, so the byte-bpe
adapter's own tokenization was never checked. This generator closes that gap:

  1. verify the pinned GGUF sha256, the pinned llama.cpp checkout commit and the
     pinned oracle sha256;
  2. run the pinned `parity_llama` oracle on the REAL GGUF with the fixed prompt
     corpus (threads=4, ctx=512) to obtain reference token ids;
  3. run `cargo run --quiet --example tokenizer_dump` on the SAME GGUF and SAME
     normalized prompts to obtain the adapter's own `encode_gguf` ids (nothing
     pre-fed);
  4. assert EXACT per-prompt id equality and decode round-trips;
  5. write a human-readable results/tokenizer-verification.md from the real run.

Nothing is hardcoded: ids come from the two executables above on every run.
Pure stdlib. Run from projects/deep-flagship/:  python3 tools/verify_tokenizer.py
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Pinned assets (verified by the orchestrator; pins are enforced below on every run).
DEFAULT_MODEL = Path("/var/tmp/opencode/parity/qwen2.5-0.5b-instruct-fp16.gguf")
DEFAULT_LLAMA_DIR = Path("/var/tmp/opencode/parity/llama.cpp")
DEFAULT_ORACLE = Path("/var/tmp/opencode/parity/parity_llama")
DEFAULT_PROMPTS = ROOT / "tools" / "prompts.txt"
DEFAULT_RESULTS = ROOT / "results" / "tokenizer-verification.md"

EXPECTED_MODEL_SHA256 = "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc"
EXPECTED_LLAMA_COMMIT = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
EXPECTED_ORACLE_SHA256 = "213521a632496bf9f5543a4df4cc4acc3e630c9ddc7d1d2cb84585066c26db8c"
THREADS = 4
CONTEXT = 512


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path):
    proc = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed for {path}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def read_prompts(path):
    # Strip each line here AND write these exact lines to a shared temp prompt
    # file (see main), so the oracle and the Rust example tokenize identical
    # normalized input -- no whitespace asymmetry between the two sides.
    text = path.read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def read_id_lines(path):
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        ids = []
        for token in line.split():
            try:
                ids.append(int(token))
            except ValueError as exc:
                raise RuntimeError(f"{path}:{lineno}: non-integer token id {token!r}: {exc}")
        rows.append(ids)
    return rows


def read_decoded_lines(path):
    # splitlines() preserves empty interior entries but drops a trailing newline.
    return path.read_text(encoding="utf-8").splitlines()


def run(cmd, label):
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-20:])
        raise RuntimeError(f"{label} exited {proc.returncode}:\n{tail}")
    return proc


def fmt_ids(ids):
    return " ".join(str(i) for i in ids) if ids else "(none)"


def render_results(rows, args, all_ok):
    prompts = read_prompts(args.prompts)
    lines = [
        "# tiny-infer tokenizer verification (real measurements)",
        "",
        f"Source: generated from pinned GGUF sha256 {EXPECTED_MODEL_SHA256} and "
        f"llama.cpp commit {EXPECTED_LLAMA_COMMIT} "
        "(no wall-clock timestamp; byte-stable across runs)",
        "",
        "Independent differential: the adapter's own `Tokenizer::encode_gguf` on the real",
        "GGUF versus the pinned llama.cpp tokenizer (`parity_llama`). No token ids are",
        "pre-fed to either side; both read the same normalized prompt file.",
        "",
        "## Pinned provenance",
        "",
        f"- GGUF: `{args.model}`",
        f"- GGUF sha256: `{EXPECTED_MODEL_SHA256}` (verified by this run)",
        f"- llama.cpp checkout: `{args.llama_dir}`",
        f"- llama.cpp commit: `{EXPECTED_LLAMA_COMMIT}` (verified via `git rev-parse HEAD`)",
        f"- Reference oracle: `{args.oracle}`",
        f"- Oracle sha256: `{EXPECTED_ORACLE_SHA256}` (verified by this run)",
        f"- Threads: {THREADS}",
        f"- Context: {CONTEXT}",
        f"- Prompts: `{args.prompts.name}` ({len(prompts)} non-empty lines)",
        "- Reference ids: pinned `parity_llama` tokenizer on the real GGUF",
        "- Adapter ids: `tiny_infer::tokenizer::Tokenizer::encode_gguf` via",
        "  `cargo run --quiet --example tokenizer_dump`",
        "- Decode round-trip: `decode_gguf(encode_gguf(prompt)) == prompt`",
        "",
        "## Per-prompt differential",
        "",
        "| # | Prompt | Reference ids | Adapter ids | Match | Decode round-trip |",
        "|---|--------|---------------|-------------|-------|-------------------|",
    ]
    for i, row in enumerate(rows, 1):
        prompt = row["prompt"].replace("|", "\\|").replace("`", "\\`")
        verdict = "match YES" if row["match"] else "match NO"
        roundtrip = "OK" if row["roundtrip"] else "FAIL"
        lines.append(
            f"| {i} | `{prompt}` | `{fmt_ids(row['reference'])}` | "
            f"`{fmt_ids(row['adapter'])}` | {verdict} | {roundtrip} |"
        )
    matched = sum(1 for row in rows if row["match"])
    rounded = sum(1 for row in rows if row["roundtrip"])
    lines += [
        "",
        "## Verdict",
        "",
        f"{matched}/{len(rows)} prompts match on exact token ids; "
        f"{rounded}/{len(rows)} decode round-trips OK. "
        + ("PASS" if all_ok else "FAIL"),
        "",
    ]
    return "\n".join(lines)


def verify():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR)
    ap.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()

    # Pin checks are mandatory regardless of path overrides; a re-run cannot
    # silently substitute a different model, checkout or oracle and still pass.
    if not args.model.is_file():
        print(f"VERIFY FAIL: GGUF not found: {args.model}", file=sys.stderr)
        return 1
    actual_sha = sha256_file(args.model)
    if actual_sha != EXPECTED_MODEL_SHA256:
        print(
            f"VERIFY FAIL: GGUF sha256 {actual_sha} != pinned {EXPECTED_MODEL_SHA256}",
            file=sys.stderr,
        )
        return 1
    actual_commit = git_head(args.llama_dir)
    if actual_commit != EXPECTED_LLAMA_COMMIT:
        print(
            f"VERIFY FAIL: llama.cpp commit {actual_commit} != pinned {EXPECTED_LLAMA_COMMIT}",
            file=sys.stderr,
        )
        return 1
    if not args.oracle.is_file():
        print(f"VERIFY FAIL: oracle not found: {args.oracle}", file=sys.stderr)
        return 1
    actual_oracle_sha = sha256_file(args.oracle)
    if actual_oracle_sha != EXPECTED_ORACLE_SHA256:
        print(
            f"VERIFY FAIL: oracle sha256 {actual_oracle_sha} != pinned {EXPECTED_ORACLE_SHA256}",
            file=sys.stderr,
        )
        return 1
    prompts = read_prompts(args.prompts)
    if not prompts:
        print(f"VERIFY FAIL: no prompts in {args.prompts}", file=sys.stderr)
        return 1
    print(f"Verified GGUF sha256: {actual_sha}")
    print(f"Verified llama.cpp commit: {actual_commit}")
    print(f"Verified oracle sha256: {actual_oracle_sha}")
    print(f"Prompts: {len(prompts)} from {args.prompts}")

    with tempfile.TemporaryDirectory(prefix="tiny-infer-verify-tokenizer-") as tmp_name:
        tmp = Path(tmp_name)
        # Both executables read this one normalized file, so neither sees raw
        # whitespace that Python's read_prompts() would have stripped away.
        norm_prompts = tmp / "prompts_normalized.txt"
        norm_prompts.write_text("\n".join(prompts) + "\n", encoding="utf-8")
        ref_tokens = tmp / "reference_ids.txt"
        ref_logits = tmp / "reference_logits.txt"
        adapter_ids = tmp / "adapter_ids.txt"
        adapter_decoded = tmp / "adapter_decoded.txt"

        run(
            [
                str(args.oracle),
                str(args.model),
                str(norm_prompts),
                str(ref_tokens),
                str(ref_logits),
                str(THREADS),
                str(CONTEXT),
            ],
            "parity_llama oracle",
        )
        run(
            [
                "cargo",
                "run",
                "--quiet",
                "--example",
                "tokenizer_dump",
                "--",
                "--model",
                str(args.model),
                "--prompts",
                str(norm_prompts),
                "--out",
                str(adapter_ids),
                "--roundtrip-out",
                str(adapter_decoded),
            ],
            "tokenizer_dump example",
        )

        reference = read_id_lines(ref_tokens)
        adapter = read_id_lines(adapter_ids)
        decoded = read_decoded_lines(adapter_decoded)

        rows = []
        problems = []
        if not (len(prompts) == len(reference) == len(adapter) == len(decoded)):
            problems.append(
                f"row count mismatch: prompts={len(prompts)} reference={len(reference)} "
                f"adapter={len(adapter)} decoded={len(decoded)}"
            )
        for i, prompt in enumerate(prompts):
            ref = reference[i] if i < len(reference) else None
            got = adapter[i] if i < len(adapter) else None
            dec = decoded[i] if i < len(decoded) else None
            match = ref is not None and got is not None and ref == got
            roundtrip = dec == prompt
            rows.append(
                {
                    "prompt": prompt,
                    "reference": ref if ref is not None else [],
                    "adapter": got if got is not None else [],
                    "match": match,
                    "roundtrip": roundtrip,
                }
            )
            if not match:
                problems.append(
                    f"prompt {i + 1} ({prompt!r}): reference {fmt_ids(ref or [])} "
                    f"!= adapter {fmt_ids(got or [])}"
                )
            if not roundtrip:
                problems.append(
                    f"prompt {i + 1} ({prompt!r}): decode round-trip {dec!r} != {prompt!r}"
                )

        all_ok = not problems
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(render_results(rows, args, all_ok), encoding="utf-8")
        print(f"Wrote {args.results} ({len(rows)} prompt rows)")

        if problems:
            print("TOKENIZER VERIFICATION: FAIL", file=sys.stderr)
            for item in problems:
                print(f"  - {item}", file=sys.stderr)
            return 1

        print(
            f"TOKENIZER VERIFICATION: PASS ({len(rows)} prompts; "
            f"all ids match exactly; all decode round-trips OK)"
        )
        return 0


def main():
    # R2-N1: never leak a raw traceback. Any uncaught RuntimeError (git_head,
    # run) or OSError (file I/O) becomes a single "VERIFY FAIL:" diagnostic with
    # exit 1. Explicit failure paths inside verify() keep their own messages.
    try:
        return verify()
    except Exception as exc:
        print(f"VERIFY FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
