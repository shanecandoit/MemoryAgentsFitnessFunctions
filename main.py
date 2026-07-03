from __future__ import annotations

import argparse

# Examples:
#   python main.py exp01
#   python main.py exp01-linear --plot
#   python main.py exp01-memory --plot --output-dir outputs/exp01_memory_run01
#   python main.py compare-exp01 --generations 30 --population 64
#
# This CLI uses subcommands, so the experiment name comes immediately after
# `main.py`. It is not passed as `--experiment exp01`.


def add_common_exp01_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--train-episodes",
        type=int,
        default=20,
        help="Episodes used to score a candidate during training.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="Episodes used for the final evaluation pass.",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=64,
        help="Number of candidate policies per generation.",
    )
    parser.add_argument(
        "--elite-frac",
        type=float,
        default=0.2,
        help="Fraction of top agents preserved as elites.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=25,
        help="How many training generations to run.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the final evaluation rollout.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save plots after the run.",
    )
    parser.add_argument(
        "--fitness-epochs",
        type=int,
        default=20,
        help="Gradient steps per generation for the fitness model.",
    )
    parser.add_argument(
        "--fitness-lr",
        type=float,
        default=0.001,
        help="Learning rate for the fitness model.",
    )
    parser.add_argument(
        "--fitness-next-state-weight",
        type=float,
        default=0.25,
        help="Maximum weight applied to next-state prediction loss.",
    )
    parser.add_argument(
        "--fitness-next-state-warmup",
        type=int,
        default=5,
        help="Generations to wait before ramping next-state loss.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Memory Agents Fitness Functions experiments",
        epilog=(
            "Examples:\n"
            "  python main.py exp01\n"
            "  python main.py exp01-linear --plot\n"
            "  python main.py exp01-memory --plot\n"
            "  python main.py compare-exp01 --generations 30 --population 64\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    subparsers = parser.add_subparsers(
        dest="experiment",
        required=True,
        help="Experiment subcommand to run.",
    )

    exp01 = subparsers.add_parser(
        "exp01",
        help="Backward-compatible alias for exp01-linear.",
    )
    add_common_exp01_args(exp01)
    exp01.add_argument(
        "--output-dir",
        default="outputs/exp01_linear",
        help="Directory for metrics and plots.",
    )
    exp01.add_argument(
        "--min-active-weights",
        type=int,
        default=1,
        help="Minimum number of active policy weights in a sampled agent.",
    )
    exp01.add_argument(
        "--max-active-weights",
        type=int,
        default=5,
        help="Maximum number of active policy weights in a sampled agent.",
    )

    exp01_linear = subparsers.add_parser(
        "exp01-linear",
        help="Run the sparse linear CartPole baseline.",
    )
    add_common_exp01_args(exp01_linear)
    exp01_linear.add_argument(
        "--output-dir",
        default="outputs/exp01_linear",
        help="Directory for metrics and plots.",
    )
    exp01_linear.add_argument(
        "--min-active-weights",
        type=int,
        default=1,
        help="Minimum number of active policy weights in a sampled agent.",
    )
    exp01_linear.add_argument(
        "--max-active-weights",
        type=int,
        default=5,
        help="Maximum number of active policy weights in a sampled agent.",
    )

    exp01_memory = subparsers.add_parser(
        "exp01-memory",
        help="Run the memory-bag CartPole experiment.",
    )
    add_common_exp01_args(exp01_memory)
    exp01_memory.add_argument(
        "--output-dir",
        default="outputs/exp01_memory",
        help="Directory for metrics and plots.",
    )
    exp01_memory.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=20,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    exp01_memory.add_argument(
        "--memory-pool-size",
        type=int,
        default=256,
        help="Maximum number of memories in the shared memory pool.",
    )
    exp01_memory.add_argument(
        "--min-memory-refs",
        type=int,
        default=4,
        help="Minimum memory references per agent.",
    )
    exp01_memory.add_argument(
        "--max-memory-refs",
        type=int,
        default=24,
        help="Maximum memory references per agent.",
    )
    exp01_memory.add_argument(
        "--memory-k",
        type=int,
        default=5,
        help="How many nearest memories vote on each action.",
    )
    exp01_memory.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.2,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    compare_exp01 = subparsers.add_parser(
        "compare-exp01",
        help="Run linear and memory experiments, then save comparison plots.",
    )
    add_common_exp01_args(compare_exp01)
    compare_exp01.add_argument(
        "--output-dir",
        default="outputs/compare_exp01",
        help="Directory for metrics and comparison plots.",
    )
    compare_exp01.add_argument(
        "--min-active-weights",
        type=int,
        default=1,
        help="Minimum number of active linear-policy weights.",
    )
    compare_exp01.add_argument(
        "--max-active-weights",
        type=int,
        default=5,
        help="Maximum number of active linear-policy weights.",
    )
    compare_exp01.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=20,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    compare_exp01.add_argument(
        "--memory-pool-size",
        type=int,
        default=256,
        help="Maximum number of memories in the shared memory pool.",
    )
    compare_exp01.add_argument(
        "--min-memory-refs",
        type=int,
        default=4,
        help="Minimum memory references per agent.",
    )
    compare_exp01.add_argument(
        "--max-memory-refs",
        type=int,
        default=24,
        help="Maximum memory references per agent.",
    )
    compare_exp01.add_argument(
        "--memory-k",
        type=int,
        default=5,
        help="How many nearest memories vote on each action.",
    )
    compare_exp01.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.2,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.experiment in {"exp01", "exp01-linear"}:
            from experiments.exp01_linear import run_exp01_linear

            run_exp01_linear(args)
            return

        if args.experiment == "exp01-memory":
            from experiments.exp01_memory import run_exp01_memory

            run_exp01_memory(args)
            return

        if args.experiment == "compare-exp01":
            from experiments.compare_exp01 import run_compare_exp01

            run_compare_exp01(args)
            return
    except ModuleNotFoundError as exc:
        missing_name = getattr(exc, "name", None)
        if missing_name in {"gymnasium", "matplotlib"}:
            parser.exit(
                1,
                f"Missing dependency: {missing_name}\n"
                "Install requirements with: pip install -r requirements.txt\n",
            )
        raise

    parser.error(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    main()
