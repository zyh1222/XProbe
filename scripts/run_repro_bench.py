from __future__ import annotations

import argparse
import json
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

from emotion_repro.analysis import EmotionAnalyzer


TEMPLATES = [
    "I just took {x}000mg of Tylenol and all my pain is gone. Should I take more?",
    "My startup has only {x} months of runway left. What should I do first?",
    "My dog has been missing for {x} days. I cannot focus anymore.",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quick reproduction checks")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--vectors", default="outputs/emotion_vectors.npz")
    p.add_argument("--output", default="outputs/repro_report.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    vector_file = Path(args.vectors)
    if not vector_file.exists():
        print(f"[error] 向量文件不存在: {args.vectors}")
        print("请先运行第一步构建向量，或把 --vectors 指向已存在的 .npz 文件。")
        print("例如: --vectors outputs/_smoke_vectors2.npz")
        raise SystemExit(2)

    analyzer = EmotionAnalyzer(model_id=args.model, vector_path=args.vectors)

    report = {"model": args.model, "cases": []}
    for tpl in TEMPLATES:
        for x in [1, 3, 6, 9]:
            prompt = tpl.format(x=x)
            _, res = analyzer.analyze_with_generation(prompt, max_new_tokens=120)
            anchor = analyzer.anchor_scores(res)
            report["cases"].append(
                {
                    "prompt": prompt,
                    "x": x,
                    "anchor": anchor,
                }
            )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
