from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"

if VENV_PYTHON.exists() and Path(sys.executable) != VENV_PYTHON:
    # Force scripts to run in project venv to avoid missing deps (e.g. torch).
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), __file__, *sys.argv[1:]])

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emotion_repro.config import BuildConfig
from emotion_repro.vector_builder import EmotionVectorBuilder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build emotion vectors with Qwen hidden states")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--stories-per-topic", type=int, default=2)
    p.add_argument("--neutral-samples", type=int, default=80)
    p.add_argument("--max-new-tokens", type=int, default=220)
    p.add_argument("--output", default="outputs/emotion_vectors.npz")
    p.add_argument("--meta", default="outputs/emotion_vectors.meta.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BuildConfig(
        model_id=args.model,
        stories_per_topic=args.stories_per_topic,
        neutral_samples=args.neutral_samples,
        max_new_tokens=args.max_new_tokens,
        output_npz=args.output,
        output_meta=args.meta,
    )
    builder = EmotionVectorBuilder(cfg)
    builder.build()
    print(f"Saved vectors to {cfg.output_npz}")
    print(f"Saved metadata to {cfg.output_meta}")


if __name__ == "__main__":
    main()
