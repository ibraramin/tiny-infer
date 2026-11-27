#!/usr/bin/env python3
"""Render a 20-40s terminal-capture GIF from real tiny-infer commands.

Run from projects/deep-flagship/:

    python3 tools/make_demo_gif.py --model /path/to/qwen2.5-0.5b-instruct-fp16.gguf

Every command output shown in the GIF is captured from a real run of this checkout;
short descriptive labels (e.g. "Loading GGUF ...") and dwell times are presentation-only
and are not claimed as captured output. Requires Pillow and a built release binary
(`cargo build --release`). No model weights are copied into the repository.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SHA = "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc"
EXPECTED_COMMIT = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"

WIDTH, HEIGHT = 1040, 620
BG = (13, 17, 23)
BAR = (22, 27, 34)
FG = (201, 209, 217)
ACCENT = (63, 185, 80)
MUTED = (110, 118, 129)
LINE_H = 24
TOP = 74
MAX_LINES = 22
WRAP_AT = 98


def font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def run(cmd):
    proc = subprocess.run(
        cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}")
    return [line.rstrip() for line in proc.stdout.splitlines() if line.strip()]


def frame(title, lines, duration):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    body_font, title_font = font(17), font(19)
    draw.rectangle([0, 0, WIDTH, 46], fill=BAR)
    draw.text((24, 12), title, font=title_font, fill=ACCENT)
    draw.text((WIDTH - 190, 16), "tiny-infer  v0.1.0", font=font(14), fill=MUTED)

    rendered = []
    for line in lines:
        rendered.extend(textwrap.wrap(line, WRAP_AT, break_long_words=True,
                                      break_on_hyphens=False) or [""])
    if len(rendered) > MAX_LINES:
        rendered = rendered[:MAX_LINES - 1] + ["... (truncated)"]
    for i, line in enumerate(rendered):
        y = TOP + i * LINE_H
        if y + LINE_H > HEIGHT - 18:
            break
        color = ACCENT if line.startswith("$ ") else FG
        draw.text((24, y), line, font=body_font, fill=color)
    return image, duration


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="path to the pinned fp16 GGUF")
    ap.add_argument("--out", default=str(ROOT / "demo.gif"), help="output GIF path")
    args = ap.parse_args()

    model = Path(args.model).resolve()
    if not model.is_file():
        raise SystemExit(f"model not found: {model}")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if len(digest) != 64 or len(EXPECTED_SHA) != 64:
        raise SystemExit("internal error: sha256 hex digest must be 64 characters")
    if digest != EXPECTED_SHA:
        raise SystemExit(f"model sha256 mismatch: {digest} != {EXPECTED_SHA}")
    if shutil.which("cargo") is None:
        raise SystemExit("cargo not found on PATH")

    run(["cargo", "build", "--quiet", "--release"])
    cli = ROOT / "target" / "release" / "tiny-infer"
    prompt = "The capital of France is"
    gen_cmd = [
        str(cli), "--model", str(model), "--prompt", prompt,
        "--max-tokens", "24", "--temperature", "0.7", "--top-p", "0.9", "--seed", "42",
    ]
    help_lines = run([str(cli), "--help"])
    gen_lines = run(gen_cmd)
    check_lines = run([sys.executable, "tools/parity.py", "check"])
    # Headline figures come from the canonical measured report, never hardcoded prose.
    report = json.loads((ROOT / "results" / "parity.json").read_text(encoding="utf-8"))
    agg, tput = report["aggregate"], report["throughput"]

    short = f"{digest[:12]}...{digest[-6:]}"
    slides = [
        ("TINY-INFER  |  from-scratch Rust LLM inference",
         ["$ ./target/release/tiny-infer --help"] + help_lines[:11], 3500),
        ("REAL RUN  |  Qwen2.5-0.5B fp16, seeded sampling",
         ["$ " + " ".join(gen_cmd).replace(str(model), "qwen2.5-0.5b-instruct-fp16.gguf"),
          "", "Loading GGUF, prefill, 24-token decode ..."], 2500),
        ("REAL OUTPUT  |  token ids (byte-bpe adapter)",
         gen_lines[:1], 3500),
        ("REAL OUTPUT  |  sampled text",
         ["model: qwen2.5-0.5b-instruct-fp16.gguf | 24 tokens | seed 42", ""]
         + (gen_lines[1:] or [""])
         + ["", "(generation stopped at the 24-token limit)"], 5500),
        ("PARITY GATE  |  vs pinned llama.cpp f16",
         ["$ python3 tools/parity.py check"] + check_lines, 4000),
        ("RESULT  |  parity, no speed claim",
         [f"llama.cpp v1.0.0 commit {EXPECTED_COMMIT}",
          f"GGUF sha256 {digest}",
          f"top-1 / top-5: {agg['top1_agreement']:.0%} / {agg['mean_top5_overlap']:.0%}"
          f"   mean KL: {agg['mean_kl']:.1e}   cosine: {agg['mean_cosine']:.7f}",
          f"{tput['tiny_tok_s']:.2f} vs {tput['llama_tok_s']:.2f} tok/s"
          f" ({tput['tiny_over_llama']:.1%}) -- no speedup claimed",
          "MIT license | published github.com/ibraramin/tiny-infer | raw data in results/parity.json"], 4000),
    ]

    frames = [frame(title, lines, duration) for title, lines, duration in slides]
    images = [f[0] for f in frames]
    durations = [f[1] for f in frames]
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out, save_all=True, append_images=images[1:], duration=durations, loop=0,
        optimize=False,
    )
    print(f"wrote {out} ({sum(durations) / 1000:.0f}s, {len(images)} frames, sha256 {short})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
