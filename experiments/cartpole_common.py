from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass
class ExperimentArtifacts:
    experiment_name: str
    best_train_score: float
    frozen_elite_score: float
    final_eval_score: float
    best_agent_summary: dict[str, Any]
    history: list[dict[str, Any]]
    agent_rows: list[dict[str, Any]]


def make_env(render: bool = False, capture_rgb: bool = False) -> gym.Env:
    render_mode = "human" if render else "rgb_array" if capture_rgb else None
    return gym.make("CartPole-v1", render_mode=render_mode)


def ensure_output_dir(path_str: str) -> Path:
    path = Path(path_str)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if dataclass_is_instance(value):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dataclass_is_instance(value: Any) -> bool:
    return hasattr(value, "__dataclass_fields__") and not isinstance(value, type)


def save_metrics(output_dir: Path, artifacts: ExperimentArtifacts) -> None:
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(asdict(artifacts), indent=2, default=_json_default),
        encoding="utf-8",
    )


def save_rgb_frame_gif(
    frames: list[np.ndarray],
    output_path: Path,
    frame_duration_ms: int,
) -> None:
    from PIL import Image

    if not frames:
        raise ValueError("Cannot export GIF with no frames.")

    pil_frames = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=frame_duration_ms,
        loop=0,
    )


def save_experiment_plots(output_dir: Path, artifacts: ExperimentArtifacts) -> None:
    import matplotlib.pyplot as plt

    generations = [int(row["generation"]) for row in artifacts.history]
    generation_best = [float(row["generation_best"]) for row in artifacts.history]
    generation_mean = [float(row["generation_mean"]) for row in artifacts.history]
    elite_mean = [float(row["elite_mean"]) for row in artifacts.history]
    frozen_elite = [float(row["frozen_elite"]) for row in artifacts.history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(generations, generation_mean, label="Population Average", linewidth=2)
    ax.plot(generations, generation_best, label="Generation Best", linewidth=2)
    ax.plot(generations, elite_mean, label="Elite Average", linewidth=2)
    ax.plot(generations, frozen_elite, label="Frozen Elite", linewidth=2)
    ax.set_title(f"{artifacts.experiment_name} Learning Curves")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(fig)

    agent_generations = [int(row["generation"]) for row in artifacts.agent_rows]
    agent_scores = [float(row["score"]) for row in artifacts.agent_rows]
    agent_elite = [int(row["is_elite"]) for row in artifacts.agent_rows]
    agent_colors = ["tab:red" if is_elite else "tab:blue" for is_elite in agent_elite]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(agent_generations, agent_scores, c=agent_colors, alpha=0.35, s=22)
    ax.set_title(f"{artifacts.experiment_name} Individual Agent Performance")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "individual_agents.png", dpi=160)
    plt.close(fig)

    agent_sizes = [int(row["size"]) for row in artifacts.agent_rows]
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        agent_sizes,
        agent_scores,
        c=agent_generations,
        cmap="viridis",
        alpha=0.45,
        s=28,
    )
    ax.set_title(f"{artifacts.experiment_name} Size vs Performance")
    ax.set_xlabel("Agent Size")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Generation")
    fig.tight_layout()
    fig.savefig(output_dir / "size_vs_performance.png", dpi=160)
    plt.close(fig)

    explainability_scores = [
        float(row["explainability_score"]) for row in artifacts.agent_rows
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        explainability_scores,
        agent_scores,
        c=agent_generations,
        cmap="plasma",
        alpha=0.45,
        s=28,
    )
    ax.set_title(f"{artifacts.experiment_name} Explainability vs Performance")
    ax.set_xlabel("Explainability Proxy Score")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Generation")
    fig.tight_layout()
    fig.savefig(output_dir / "explainability_vs_performance.png", dpi=160)
    plt.close(fig)

    fitness_value_loss = [float(row["fitness_value_loss"]) for row in artifacts.history]
    fitness_next_state_loss = [
        float(row["fitness_next_state_loss"]) for row in artifacts.history
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(generations, fitness_value_loss, label="Value Head Loss", linewidth=2)
    ax.plot(
        generations,
        fitness_next_state_loss,
        label="Next-State Head Loss",
        linewidth=2,
    )
    ax.set_title(f"{artifacts.experiment_name} Fitness Model Losses")
    ax.set_xlabel("Generation")
    ax.set_ylabel("MSE Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fitness_losses.png", dpi=160)
    plt.close(fig)


def save_compare_plots(
    output_dir: Path,
    linear: ExperimentArtifacts,
    memory: ExperimentArtifacts,
) -> None:
    import matplotlib.pyplot as plt

    compare_path = output_dir / "compare_summary.json"
    compare_payload = {
        "linear": asdict(linear),
        "memory": asdict(memory),
    }
    compare_path.write_text(
        json.dumps(compare_payload, indent=2, default=_json_default),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    for artifacts, label in [(linear, "Linear"), (memory, "Memory")]:
        generations = [int(row["generation"]) for row in artifacts.history]
        frozen_elite = [float(row["frozen_elite"]) for row in artifacts.history]
        generation_mean = [float(row["generation_mean"]) for row in artifacts.history]
        ax.plot(generations, generation_mean, label=f"{label} Avg", linewidth=2)
        ax.plot(
            generations,
            frozen_elite,
            label=f"{label} Frozen Elite",
            linewidth=2,
            linestyle="--",
        )
    ax.set_title("Linear vs Memory Learning Curves")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "compare_learning_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for artifacts, color, label in [
        (linear, "tab:blue", "Linear"),
        (memory, "tab:orange", "Memory"),
    ]:
        sizes = [int(row["size"]) for row in artifacts.agent_rows]
        scores = [float(row["score"]) for row in artifacts.agent_rows]
        ax.scatter(sizes, scores, alpha=0.35, s=24, c=color, label=label)
    ax.set_title("Linear vs Memory Size/Performance")
    ax.set_xlabel("Agent Size")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "compare_size_vs_performance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for artifacts, color, label in [
        (linear, "tab:green", "Linear"),
        (memory, "tab:red", "Memory"),
    ]:
        explainability = [
            float(row["explainability_score"]) for row in artifacts.agent_rows
        ]
        scores = [float(row["score"]) for row in artifacts.agent_rows]
        ax.scatter(explainability, scores, alpha=0.35, s=24, c=color, label=label)
    ax.set_title("Linear vs Memory Explainability/Performance")
    ax.set_xlabel("Explainability Proxy Score")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "compare_explainability_vs_performance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    for artifacts, label in [(linear, "Linear"), (memory, "Memory")]:
        generations = [int(row["generation"]) for row in artifacts.history]
        fitness_value_loss = [float(row["fitness_value_loss"]) for row in artifacts.history]
        fitness_next_state_loss = [
            float(row["fitness_next_state_loss"]) for row in artifacts.history
        ]
        next_state_weight = [
            float(row["fitness_next_state_weight"]) for row in artifacts.history
        ]
        axes[0].plot(generations, fitness_value_loss, label=f"{label} Value", linewidth=2)
        axes[0].plot(
            generations,
            fitness_next_state_loss,
            label=f"{label} Next-State",
            linewidth=2,
            linestyle="--",
        )
        axes[1].plot(
            generations,
            next_state_weight,
            label=f"{label} Next-State Weight",
            linewidth=2,
        )

    axes[0].set_title("Linear vs Memory Fitness Model Losses")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Fitness Next-State Weight Schedule")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Weight")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "compare_fitness_losses.png", dpi=160)
    plt.close(fig)
