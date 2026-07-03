from __future__ import annotations

import argparse

from experiments.cartpole_common import ensure_output_dir, save_compare_plots
from experiments.exp03_linear import train_exp03_linear
from experiments.exp03_memory import train_exp03_memory


def _with_output_dir(args: argparse.Namespace, output_dir: str) -> argparse.Namespace:
    clone = argparse.Namespace(**vars(args))
    clone.output_dir = output_dir
    clone.plot = True
    return clone


def run_compare_exp03(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)
    linear_args = _with_output_dir(args, str(output_dir / "linear"))
    memory_args = _with_output_dir(args, str(output_dir / "memory"))
    linear_artifacts = train_exp03_linear(linear_args, ensure_output_dir(linear_args.output_dir))
    memory_artifacts = train_exp03_memory(memory_args, ensure_output_dir(memory_args.output_dir))
    save_compare_plots(output_dir, linear_artifacts, memory_artifacts)
    print()
    print("[compare_exp03] finished")
    print(f"[compare_exp03] linear_final_eval={linear_artifacts.final_eval_score:.3f}")
    print(f"[compare_exp03] memory_final_eval={memory_artifacts.final_eval_score:.3f}")
    print(f"[compare_exp03] compare_dir={output_dir}")
