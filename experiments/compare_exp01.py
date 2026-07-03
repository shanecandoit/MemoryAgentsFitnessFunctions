from __future__ import annotations

import argparse

from experiments.cartpole_common import ensure_output_dir, save_compare_plots
from experiments.exp01_linear import train_linear_experiment
from experiments.exp01_memory import train_memory_experiment


def _with_output_dir(args: argparse.Namespace, output_dir: str, render: bool) -> argparse.Namespace:
    clone = argparse.Namespace(**vars(args))
    clone.output_dir = output_dir
    clone.render = render
    clone.plot = True
    return clone


def run_compare_exp01(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)

    linear_args = _with_output_dir(
        args,
        output_dir=str(output_dir / "linear"),
        render=False,
    )
    memory_args = _with_output_dir(
        args,
        output_dir=str(output_dir / "memory"),
        render=False,
    )

    linear_artifacts = train_linear_experiment(
        linear_args,
        ensure_output_dir(linear_args.output_dir),
    )
    memory_artifacts = train_memory_experiment(
        memory_args,
        ensure_output_dir(memory_args.output_dir),
    )
    save_compare_plots(output_dir, linear_artifacts, memory_artifacts)

    print()
    print("[compare_exp01] finished")
    print(f"[compare_exp01] linear_final_eval={linear_artifacts.final_eval_score:.2f}")
    print(f"[compare_exp01] memory_final_eval={memory_artifacts.final_eval_score:.2f}")
    print(f"[compare_exp01] compare_dir={output_dir}")
