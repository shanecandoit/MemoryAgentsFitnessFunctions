from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.cartpole_common import (
    ExperimentArtifacts,
    ensure_output_dir,
    make_env,
    save_rgb_frame_gif,
    save_experiment_plots,
    save_metrics,
)
from experiments.fitness_model import FitnessBatch, FitnessReplayBuffer, SimpleFitnessModel


@dataclass
class SearchState:
    mean: np.ndarray
    std: np.ndarray


@dataclass
class EpisodeEvaluation:
    score: float
    transitions: FitnessBatch
    avg_margin: float
    avg_top_feature_share: float


class LinearCartPolePolicy:
    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights.astype(np.float64, copy=False)

    def act_with_info(self, observation: np.ndarray) -> tuple[int, dict[str, float]]:
        feature_contribs = observation * self.weights[:-1]
        bias = self.weights[-1]
        score = float(feature_contribs.sum() + bias)
        denom = float(np.abs(feature_contribs).sum() + abs(bias) + 1e-6)
        margin = abs(score) / denom
        all_contribs = np.append(feature_contribs, bias)
        top_share = float(np.max(np.abs(all_contribs)) / (np.abs(all_contribs).sum() + 1e-6))
        action = int(score >= 0.0)
        return action, {"margin": margin, "top_feature_share": top_share}


def init_search(rng: np.random.Generator, param_count: int) -> SearchState:
    mean = rng.normal(0.0, 0.25, size=param_count)
    std = np.full(param_count, 1.0, dtype=np.float64)
    return SearchState(mean=mean, std=std)


def sample_masks(
    rng: np.random.Generator,
    population_size: int,
    param_count: int,
    min_active_weights: int,
    max_active_weights: int,
) -> np.ndarray:
    min_active = max(1, min(min_active_weights, param_count))
    max_active = max(min_active, min(max_active_weights, param_count))
    masks = np.zeros((population_size, param_count), dtype=np.float64)

    for idx in range(population_size):
        active_count = int(rng.integers(min_active, max_active + 1))
        active_indices = rng.choice(param_count, size=active_count, replace=False)
        masks[idx, active_indices] = 1.0

    return masks


def sample_population(
    rng: np.random.Generator,
    search: SearchState,
    population_size: int,
    min_active_weights: int,
    max_active_weights: int,
) -> np.ndarray:
    noise = rng.normal(size=(population_size, search.mean.shape[0]))
    masks = sample_masks(
        rng,
        population_size=population_size,
        param_count=search.mean.shape[0],
        min_active_weights=min_active_weights,
        max_active_weights=max_active_weights,
    )
    return (search.mean + noise * search.std) * masks


def update_search(population: np.ndarray, scores: np.ndarray, elite_frac: float) -> SearchState:
    elite_count = max(1, int(len(population) * elite_frac))
    elite_indices = np.argsort(scores)[-elite_count:]
    elite = population[elite_indices]
    mean = elite.mean(axis=0)
    std = np.maximum(elite.std(axis=0), 0.05)
    return SearchState(mean=mean, std=std)


def rollout_linear_episode(
    weights: np.ndarray,
    seed: int,
    render: bool = False,
) -> EpisodeEvaluation:
    env = make_env(render=render)
    policy = LinearCartPolePolicy(weights)
    observation, _ = env.reset(seed=seed)

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    margins: list[float] = []
    top_shares: list[float] = []

    try:
        while True:
            action, info = policy.act_with_info(observation)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            observations.append(observation.copy())
            actions.append(action)
            rewards.append(float(reward))
            next_observations.append(next_observation.copy())
            margins.append(float(info["margin"]))
            top_shares.append(float(info["top_feature_share"]))
            observation = next_observation
            if terminated or truncated:
                break
    finally:
        env.close()

    returns = discounted_returns(rewards)
    features = np.column_stack(
        [np.array(observations, dtype=np.float64), np.array(actions, dtype=np.float64)]
    )
    transitions = FitnessBatch(
        features=features,
        value_targets=returns.reshape(-1, 1),
        next_state_targets=np.array(next_observations, dtype=np.float64),
    )

    return EpisodeEvaluation(
        score=float(sum(rewards)),
        transitions=transitions,
        avg_margin=float(np.mean(margins)),
        avg_top_feature_share=float(np.mean(top_shares)),
    )


def export_linear_episode_gif(
    weights: np.ndarray,
    seed: int,
    output_path: Path,
    frame_duration_ms: int,
) -> None:
    env = make_env(capture_rgb=True)
    policy = LinearCartPolePolicy(weights)
    observation, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = []

    try:
        first_frame = env.render()
        if first_frame is not None:
            frames.append(np.asarray(first_frame))
        while True:
            action, _ = policy.act_with_info(observation)
            observation, _, terminated, truncated, _ = env.step(action)
            frame = env.render()
            if frame is not None:
                frames.append(np.asarray(frame))
            if terminated or truncated:
                break
    finally:
        env.close()

    save_rgb_frame_gif(frames, output_path, frame_duration_ms)


def discounted_returns(rewards: list[float], gamma: float = 0.99) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = rewards[idx] + gamma * running
        returns[idx] = running
    return returns


def explainability_score(size: int, top_share: float, margin: float, max_size: int) -> float:
    size_term = 1.0 - ((size - 1) / max(1, max_size - 1))
    return float(np.clip(0.45 * size_term + 0.3 * top_share + 0.25 * min(margin, 1.0), 0.0, 1.0))


def train_linear_experiment(args: argparse.Namespace, output_dir: Path) -> ExperimentArtifacts:
    rng = np.random.default_rng(args.seed)
    param_count = 5
    search = init_search(rng, param_count)
    fitness_model = SimpleFitnessModel(input_dim=5, hidden_dim=16, output_dim=4, seed=args.seed)
    replay = FitnessReplayBuffer()

    best_weights = search.mean.copy()
    best_train_score = float("-inf")
    frozen_elite_score = float("-inf")
    history: list[dict[str, float | int]] = []
    agent_rows: list[dict[str, float | int]] = []

    for generation in range(1, args.generations + 1):
        population = sample_population(
            rng,
            search,
            args.population,
            min_active_weights=args.min_active_weights,
            max_active_weights=args.max_active_weights,
        )
        scores: list[float] = []
        batches: list[FitnessBatch] = []

        for idx, weights in enumerate(population):
            episode = rollout_linear_episode(weights, seed=args.seed + generation * 10_000 + idx * 100)
            scores.append(episode.score)
            batches.append(episode.transitions)
            size = int(np.count_nonzero(np.abs(weights) > 1e-12))
            top_share = float(
                np.max(np.abs(weights)) / (np.abs(weights).sum() + 1e-6)
            )
            row_margin = episode.avg_margin
            row_explainability = explainability_score(
                size=size,
                top_share=max(top_share, episode.avg_top_feature_share),
                margin=row_margin,
                max_size=param_count,
            )
            agent_rows.append(
                {
                    "generation": generation,
                    "agent_index": idx,
                    "score": episode.score,
                    "size": size,
                    "top_feature_share": top_share,
                    "decision_margin": row_margin,
                    "explainability_score": row_explainability,
                    "is_elite": 0,
                }
            )

        score_array = np.array(scores, dtype=np.float64)
        elite_count = max(1, int(len(population) * args.elite_frac))
        elite_indices = np.argsort(score_array)[-elite_count:]
        for elite_idx in elite_indices:
            agent_rows[-args.population + elite_idx]["is_elite"] = 1

        generation_best_idx = int(np.argmax(score_array))
        generation_best_score = float(score_array[generation_best_idx])
        generation_best_weights = population[generation_best_idx]
        generation_mean = float(score_array.mean())
        elite_mean = float(score_array[elite_indices].mean())

        if generation_best_score > best_train_score:
            best_train_score = generation_best_score
            best_weights = generation_best_weights.copy()
            frozen_elite_score = evaluate_linear_policy(
                best_weights,
                episodes=args.eval_episodes,
                seed=args.seed + 2_000_000 + generation * 1000,
                render=False,
            )

        for batch in batches:
            replay.add(batch)
        next_state_weight = compute_next_state_weight(args, generation)
        fitness_metrics = fitness_model.train(
            replay.as_batch(),
            epochs=args.fitness_epochs,
            learning_rate=args.fitness_lr,
            next_state_weight=next_state_weight,
        )

        history.append(
            {
                "generation": generation,
                "generation_best": generation_best_score,
                "generation_mean": generation_mean,
                "generation_std": float(score_array.std()),
                "elite_mean": elite_mean,
                "frozen_elite": frozen_elite_score,
                "global_best_train": best_train_score,
                "fitness_value_loss": fitness_metrics.value_loss,
                "fitness_next_state_loss": fitness_metrics.next_state_loss,
                "fitness_sample_count": fitness_metrics.sample_count,
                "fitness_next_state_weight": next_state_weight,
            }
        )

        print(
            f"[exp01_linear] generation={generation:03d} "
            f"best={generation_best_score:.2f} "
            f"mean={generation_mean:.2f} "
            f"elite_mean={elite_mean:.2f} "
            f"frozen_elite={frozen_elite_score:.2f} "
            f"value_loss={fitness_metrics.value_loss:.3f} "
            f"next_state_loss={fitness_metrics.next_state_loss:.3f}"
        )

        search = update_search(population, score_array, args.elite_frac)

    final_eval_score = evaluate_linear_policy(
        best_weights,
        episodes=args.eval_episodes,
        seed=args.seed + 999_999,
        render=args.render,
    )

    artifacts = ExperimentArtifacts(
        experiment_name="exp01_linear",
        best_train_score=best_train_score,
        frozen_elite_score=frozen_elite_score,
        final_eval_score=final_eval_score,
        best_agent_summary={
            "weights": best_weights.tolist(),
            "active_weight_count": int(np.count_nonzero(np.abs(best_weights) > 1e-12)),
            "top_weight_share": float(np.max(np.abs(best_weights)) / (np.abs(best_weights).sum() + 1e-6)),
        },
        history=history,
        agent_rows=agent_rows,
    )
    save_metrics(output_dir, artifacts)
    if args.plot:
        save_experiment_plots(output_dir, artifacts)
    if args.export_gif:
        export_linear_episode_gif(
            best_weights,
            seed=args.seed + 999_999,
            output_path=output_dir / "episodes" / "final_eval.gif",
            frame_duration_ms=args.gif_frame_duration_ms,
        )
    return artifacts


def compute_next_state_weight(args: argparse.Namespace, generation: int) -> float:
    if generation <= args.fitness_next_state_warmup:
        return 0.0
    progress = (generation - args.fitness_next_state_warmup) / max(
        1, args.generations - args.fitness_next_state_warmup
    )
    return float(progress * args.fitness_next_state_weight)


def evaluate_linear_policy(
    weights: np.ndarray,
    episodes: int,
    seed: int,
    render: bool,
) -> float:
    scores: list[float] = []
    for episode_idx in range(episodes):
        episode = rollout_linear_episode(weights, seed=seed + episode_idx, render=render)
        scores.append(episode.score)
    return float(np.mean(scores))


def run_exp01_linear(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)
    artifacts = train_linear_experiment(args, output_dir)
    print()
    print("[exp01_linear] finished")
    print(f"[exp01_linear] best_train_score={artifacts.best_train_score:.2f}")
    print(f"[exp01_linear] frozen_elite_score={artifacts.frozen_elite_score:.2f}")
    print(f"[exp01_linear] final_eval_score={artifacts.final_eval_score:.2f}")
    print(f"[exp01_linear] metrics_path={output_dir / 'metrics.json'}")
    if args.plot:
        print(f"[exp01_linear] plots_dir={output_dir}")
    if args.export_gif:
        print(f"[exp01_linear] gif_path={output_dir / 'episodes' / 'final_eval.gif'}")
