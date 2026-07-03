from __future__ import annotations

import argparse

# Examples:
#   python main.py exp01
#   python main.py exp01-linear --plot
#   python main.py exp01-memory --plot --output-dir outputs/exp01_memory_run01
#   python main.py compare-exp01 --generations 30 --population 64
#   python main.py exp02-linear --plot
#   python main.py exp02-memory --plot
#   python main.py compare-exp02 --generations 20 --population 32
#   python main.py exp03-linear --plot
#   python main.py exp03-memory --plot
#   python main.py compare-exp03 --generations 20 --population 24
#   python main.py export-exp03-episode --episode-path outputs/exp03_linear/episodes/final_eval.json --format html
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
        "--export-gif",
        action="store_true",
        help="Save a final evaluation GIF when the experiment supports it.",
    )
    parser.add_argument(
        "--gif-frame-duration-ms",
        type=int,
        default=80,
        help="Delay per frame for saved evaluation GIFs.",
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
            "  python main.py exp02-linear --plot\n"
            "  python main.py exp02-memory --plot\n"
            "  python main.py compare-exp02 --generations 20 --population 32\n"
            "  python main.py exp03-linear --plot\n"
            "  python main.py exp03-memory --plot\n"
            "  python main.py compare-exp03 --generations 20 --population 24\n"
            "  python main.py export-exp03-episode --episode-path outputs/exp03_linear/episodes/final_eval.json --format html\n"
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

    exp02_linear = subparsers.add_parser(
        "exp02-linear",
        help="Run the sparse linear LunarLander baseline.",
    )
    add_common_exp01_args(exp02_linear)
    exp02_linear.add_argument(
        "--output-dir",
        default="outputs/exp02_linear",
        help="Directory for metrics and plots.",
    )
    exp02_linear.add_argument(
        "--min-active-weights",
        type=int,
        default=4,
        help="Minimum number of active policy weights in a sampled agent.",
    )
    exp02_linear.add_argument(
        "--max-active-weights",
        type=int,
        default=36,
        help="Maximum number of active policy weights in a sampled agent.",
    )

    exp02_memory = subparsers.add_parser(
        "exp02-memory",
        help="Run the memory-bag LunarLander experiment.",
    )
    add_common_exp01_args(exp02_memory)
    exp02_memory.add_argument(
        "--output-dir",
        default="outputs/exp02_memory",
        help="Directory for metrics and plots.",
    )
    exp02_memory.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=30,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    exp02_memory.add_argument(
        "--memory-pool-size",
        type=int,
        default=384,
        help="Maximum number of memories in the shared memory pool.",
    )
    exp02_memory.add_argument(
        "--min-memory-refs",
        type=int,
        default=6,
        help="Minimum memory references per agent.",
    )
    exp02_memory.add_argument(
        "--max-memory-refs",
        type=int,
        default=32,
        help="Maximum memory references per agent.",
    )
    exp02_memory.add_argument(
        "--memory-k",
        type=int,
        default=7,
        help="How many nearest memories vote on each action.",
    )
    exp02_memory.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.2,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    compare_exp02 = subparsers.add_parser(
        "compare-exp02",
        help="Run linear and memory LunarLander experiments, then save comparison plots.",
    )
    add_common_exp01_args(compare_exp02)
    compare_exp02.add_argument(
        "--output-dir",
        default="outputs/compare_exp02",
        help="Directory for metrics and comparison plots.",
    )
    compare_exp02.add_argument(
        "--min-active-weights",
        type=int,
        default=4,
        help="Minimum number of active linear-policy weights.",
    )
    compare_exp02.add_argument(
        "--max-active-weights",
        type=int,
        default=36,
        help="Maximum number of active linear-policy weights.",
    )
    compare_exp02.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=30,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    compare_exp02.add_argument(
        "--memory-pool-size",
        type=int,
        default=384,
        help="Maximum number of memories in the shared memory pool.",
    )
    compare_exp02.add_argument(
        "--min-memory-refs",
        type=int,
        default=6,
        help="Minimum memory references per agent.",
    )
    compare_exp02.add_argument(
        "--max-memory-refs",
        type=int,
        default=32,
        help="Maximum memory references per agent.",
    )
    compare_exp02.add_argument(
        "--memory-k",
        type=int,
        default=7,
        help="How many nearest memories vote on each action.",
    )
    compare_exp02.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.2,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    exp03_linear = subparsers.add_parser(
        "exp03-linear",
        help="Run the sparse linear 8x8 Othello baseline.",
    )
    add_common_exp01_args(exp03_linear)
    exp03_linear.add_argument(
        "--output-dir",
        default="outputs/exp03_linear",
        help="Directory for metrics, plots, and episode traces.",
    )
    exp03_linear.add_argument(
        "--min-active-weights",
        type=int,
        default=48,
        help="Minimum number of active policy weights in a sampled agent.",
    )
    exp03_linear.add_argument(
        "--max-active-weights",
        type=int,
        default=384,
        help="Maximum number of active policy weights in a sampled agent.",
    )

    exp03_memory = subparsers.add_parser(
        "exp03-memory",
        help="Run the memory-bag 8x8 Othello experiment.",
    )
    add_common_exp01_args(exp03_memory)
    exp03_memory.add_argument(
        "--output-dir",
        default="outputs/exp03_memory",
        help="Directory for metrics, plots, and episode traces.",
    )
    exp03_memory.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=40,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    exp03_memory.add_argument(
        "--memory-pool-size",
        type=int,
        default=512,
        help="Maximum number of memories in the shared memory pool.",
    )
    exp03_memory.add_argument(
        "--min-memory-refs",
        type=int,
        default=8,
        help="Minimum memory references per agent.",
    )
    exp03_memory.add_argument(
        "--max-memory-refs",
        type=int,
        default=48,
        help="Maximum memory references per agent.",
    )
    exp03_memory.add_argument(
        "--memory-k",
        type=int,
        default=9,
        help="How many nearest memories vote on each action.",
    )
    exp03_memory.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.15,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    compare_exp03 = subparsers.add_parser(
        "compare-exp03",
        help="Run linear and memory Othello experiments, then save comparison plots.",
    )
    add_common_exp01_args(compare_exp03)
    compare_exp03.add_argument(
        "--output-dir",
        default="outputs/compare_exp03",
        help="Directory for metrics, plots, and comparison traces.",
    )
    compare_exp03.add_argument(
        "--min-active-weights",
        type=int,
        default=48,
        help="Minimum number of active linear-policy weights.",
    )
    compare_exp03.add_argument(
        "--max-active-weights",
        type=int,
        default=384,
        help="Maximum number of active linear-policy weights.",
    )
    compare_exp03.add_argument(
        "--memory-pool-episodes",
        type=int,
        default=40,
        help="Random episodes used to bootstrap the shared memory pool.",
    )
    compare_exp03.add_argument(
        "--memory-pool-size",
        type=int,
        default=512,
        help="Maximum number of memories in the shared memory pool.",
    )
    compare_exp03.add_argument(
        "--min-memory-refs",
        type=int,
        default=8,
        help="Minimum memory references per agent.",
    )
    compare_exp03.add_argument(
        "--max-memory-refs",
        type=int,
        default=48,
        help="Maximum memory references per agent.",
    )
    compare_exp03.add_argument(
        "--memory-k",
        type=int,
        default=9,
        help="How many nearest memories vote on each action.",
    )
    compare_exp03.add_argument(
        "--memory-mutation-scale",
        type=float,
        default=0.15,
        help="Standard deviation of memory-agent weight mutation noise.",
    )

    export_exp03 = subparsers.add_parser(
        "export-exp03-episode",
        help="Convert a saved exp03 episode JSON trace into HTML or GIF.",
    )
    export_exp03.add_argument(
        "--episode-path",
        required=True,
        help="Path to an exp03 episode JSON trace.",
    )
    export_exp03.add_argument(
        "--format",
        choices=("html", "gif"),
        default="html",
        help="Output format to generate.",
    )
    export_exp03.add_argument(
        "--output-path",
        default=None,
        help="Optional explicit output path. Defaults beside the episode trace.",
    )
    export_exp03.add_argument(
        "--frame-duration-ms",
        type=int,
        default=700,
        help="Delay per frame for playback exports.",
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

        if args.experiment == "exp02-linear":
            from experiments.exp02_linear import run_exp02_linear

            run_exp02_linear(args)
            return

        if args.experiment == "exp02-memory":
            from experiments.exp02_memory import run_exp02_memory

            run_exp02_memory(args)
            return

        if args.experiment == "compare-exp02":
            from experiments.compare_exp02 import run_compare_exp02

            run_compare_exp02(args)
            return

        if args.experiment == "exp03-linear":
            from experiments.exp03_linear import run_exp03_linear

            run_exp03_linear(args)
            return

        if args.experiment == "exp03-memory":
            from experiments.exp03_memory import run_exp03_memory

            run_exp03_memory(args)
            return

        if args.experiment == "compare-exp03":
            from experiments.compare_exp03 import run_compare_exp03

            run_compare_exp03(args)
            return

        if args.experiment == "export-exp03-episode":
            from pathlib import Path

            from experiments.othello_common import export_episode_gif, export_episode_html

            episode_path = Path(args.episode_path)
            output_path = Path(args.output_path) if args.output_path else episode_path.with_suffix(f".{args.format}")
            if args.format == "gif":
                export_episode_gif(episode_path, output_path, args.frame_duration_ms)
            else:
                export_episode_html(episode_path, output_path, args.frame_duration_ms)
            print(f"[export_exp03_episode] output_path={output_path}")
            return
    except ModuleNotFoundError as exc:
        missing_name = getattr(exc, "name", None)
        if missing_name in {"gymnasium", "matplotlib", "Box2D", "box2d", "PIL"}:
            parser.exit(
                1,
                f"Missing dependency: {missing_name}\n"
                "Install requirements with: pip install -r requirements.txt\n",
            )
        raise

    parser.error(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    main()
