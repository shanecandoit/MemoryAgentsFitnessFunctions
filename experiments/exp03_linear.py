from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.cartpole_common import (
    ExperimentArtifacts,
    ensure_output_dir,
    save_experiment_plots,
    save_metrics,
)
from experiments.fitness_model import FitnessBatch, FitnessReplayBuffer, SimpleFitnessModel
from experiments.othello_common import (
    ACTION_DIM,
    BLACK,
    OBS_DIM,
    OthelloVsGreedyEnv,
    PASS_ACTION,
    EpisodeTrace,
    action_to_label,
    count_discs,
    export_episode_gif,
    legal_moves,
    save_episode_trace,
    trace_frame,
)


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
    trace: EpisodeTrace | None = None


class LinearOthelloPolicy:
    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights.astype(np.float64, copy=False)
        split = OBS_DIM * ACTION_DIM
        self.weight_matrix = self.weights[:split].reshape(OBS_DIM, ACTION_DIM)
        self.bias = self.weights[split:]

    def act_with_info(self, observation: np.ndarray, legal_actions: list[int]) -> tuple[int, dict[str, float]]:
        logits = observation @ self.weight_matrix + self.bias
        masked_logits = np.full(ACTION_DIM, -np.inf, dtype=np.float64)
        masked_logits[legal_actions] = logits[legal_actions]
        action = int(np.argmax(masked_logits))

        legal_logits = logits[legal_actions]
        if len(legal_logits) > 1:
            top_two = np.sort(legal_logits)[-2:]
            margin = float((top_two[-1] - top_two[-2]) / (np.abs(legal_logits).sum() + 1e-6))
        else:
            margin = 1.0

        action_contribs = observation * self.weight_matrix[:, action]
        denom = float(np.abs(action_contribs).sum() + abs(self.bias[action]) + 1e-6)
        top_feature_share = float(
            max(np.abs(action_contribs).max(initial=0.0), abs(self.bias[action])) / denom
        )
        return action, {"margin": margin, "top_feature_share": top_feature_share}


def init_search(rng: np.random.Generator, param_count: int) -> SearchState:
    mean = rng.normal(0.0, 0.1, size=param_count)
    std = np.full(param_count, 0.35, dtype=np.float64)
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
    masks = sample_masks(rng, population_size, search.mean.shape[0], min_active_weights, max_active_weights)
    return (search.mean + noise * search.std) * masks


def update_search(population: np.ndarray, scores: np.ndarray, elite_frac: float) -> SearchState:
    elite_count = max(1, int(len(population) * elite_frac))
    elite_indices = np.argsort(scores)[-elite_count:]
    elite = population[elite_indices]
    mean = elite.mean(axis=0)
    std = np.maximum(elite.std(axis=0), 0.03)
    return SearchState(mean=mean, std=std)


def discounted_returns(rewards: list[float], gamma: float = 0.99) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = rewards[idx] + gamma * running
        returns[idx] = running
    return returns


def rollout_episode(weights: np.ndarray, seed: int, capture_trace: bool = False) -> EpisodeEvaluation:
    env = OthelloVsGreedyEnv()
    policy = LinearOthelloPolicy(weights)
    observation, _ = env.reset(seed=seed)

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    margins: list[float] = []
    top_shares: list[float] = []
    frames = [trace_frame(env.board, "start position", None, None)] if capture_trace else []

    while True:
        legal_actions = legal_moves(env.board, BLACK)
        action, info = policy.act_with_info(observation, legal_actions)
        next_observation, reward, terminated, truncated, step_info = env.step(action)
        observations.append(observation.copy())
        actions.append(action)
        rewards.append(float(reward))
        next_observations.append(next_observation.copy())
        margins.append(float(info["margin"]))
        top_shares.append(float(info["top_feature_share"]))

        if capture_trace:
            board_after = np.array(step_info["board_after"], dtype=np.int8).reshape(8, 8)
            frames.append(
                trace_frame(
                    board_after,
                    label=(
                        f"black {action_to_label(int(step_info['black_action']))}, "
                        f"white {action_to_label(int(step_info['opponent_action']))}"
                    ),
                    last_action=(
                        int(step_info["opponent_action"])
                        if int(step_info["opponent_action"]) != PASS_ACTION
                        else int(step_info["black_action"])
                    ),
                    last_player=(
                        "white"
                        if int(step_info["opponent_action"]) != PASS_ACTION
                        else "black"
                    ),
                )
            )

        observation = next_observation
        if terminated or truncated:
            break

    returns = discounted_returns(rewards)
    transitions = FitnessBatch(
        features=np.column_stack([np.array(observations, dtype=np.float64), np.array(actions, dtype=np.float64)]),
        value_targets=returns.reshape(-1, 1),
        next_state_targets=np.array(next_observations, dtype=np.float64),
    )

    trace = None
    if capture_trace:
        black_count, white_count = count_discs(env.board)
        trace = EpisodeTrace(
            environment="exp03_othello_8x8",
            seed=seed,
            total_reward=float(sum(rewards)),
            winner="black" if black_count > white_count else "white" if white_count > black_count else "draw",
            black_count=black_count,
            white_count=white_count,
            frames=frames,
        )

    return EpisodeEvaluation(
        score=float(sum(rewards)),
        transitions=transitions,
        avg_margin=float(np.mean(margins)),
        avg_top_feature_share=float(np.mean(top_shares)),
        trace=trace,
    )


def explainability_score(size: int, top_share: float, margin: float, max_size: int) -> float:
    size_term = 1.0 - ((size - 1) / max(1, max_size - 1))
    return float(np.clip(0.45 * size_term + 0.3 * top_share + 0.25 * min(margin, 1.0), 0.0, 1.0))


def compute_next_state_weight(args: argparse.Namespace, generation: int) -> float:
    if generation <= args.fitness_next_state_warmup:
        return 0.0
    progress = (generation - args.fitness_next_state_warmup) / max(1, args.generations - args.fitness_next_state_warmup)
    return float(progress * args.fitness_next_state_weight)


def evaluate_policy(weights: np.ndarray, episodes: int, seed: int) -> float:
    scores: list[float] = []
    for episode_idx in range(episodes):
        scores.append(rollout_episode(weights, seed + episode_idx, capture_trace=False).score)
    return float(np.mean(scores))


def sample_generation_labels(total_generations: int) -> dict[int, str]:
    points = [1, max(1, (total_generations + 1) // 2), total_generations]
    labels = ["early", "mid", "late"]
    mapping: dict[int, str] = {}
    for generation, label in zip(points, labels, strict=True):
        mapping.setdefault(generation, label)
    return mapping


def train_exp03_linear(args: argparse.Namespace, output_dir: Path) -> ExperimentArtifacts:
    rng = np.random.default_rng(args.seed)
    param_count = OBS_DIM * ACTION_DIM + ACTION_DIM
    search = init_search(rng, param_count)
    fitness_model = SimpleFitnessModel(input_dim=OBS_DIM + 1, hidden_dim=64, output_dim=OBS_DIM, seed=args.seed)
    replay = FitnessReplayBuffer()

    best_weights = search.mean.copy()
    best_train_score = float("-inf")
    frozen_elite_score = float("-inf")
    history: list[dict[str, float | int]] = []
    agent_rows: list[dict[str, float | int]] = []
    sample_labels = sample_generation_labels(args.generations)

    for generation in range(1, args.generations + 1):
        population = sample_population(rng, search, args.population, args.min_active_weights, args.max_active_weights)
        scores: list[float] = []
        batches: list[FitnessBatch] = []

        for idx, weights in enumerate(population):
            episode = rollout_episode(weights, seed=args.seed + generation * 10_000 + idx * 100)
            scores.append(episode.score)
            batches.append(episode.transitions)
            size = int(np.count_nonzero(np.abs(weights) > 1e-12))
            top_share = float(np.max(np.abs(weights)) / (np.abs(weights).sum() + 1e-6))
            agent_rows.append(
                {
                    "generation": generation,
                    "agent_index": idx,
                    "score": episode.score,
                    "size": size,
                    "top_feature_share": top_share,
                    "decision_margin": episode.avg_margin,
                    "explainability_score": explainability_score(
                        size,
                        max(top_share, episode.avg_top_feature_share),
                        episode.avg_margin,
                        param_count,
                    ),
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
        generation_mean = float(score_array.mean())
        elite_mean = float(score_array[elite_indices].mean())

        if generation_best_score > best_train_score:
            best_train_score = generation_best_score
            best_weights = population[generation_best_idx].copy()
            frozen_elite_score = evaluate_policy(best_weights, args.eval_episodes, args.seed + 2_000_000 + generation * 1000)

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
            f"[exp03_linear] generation={generation:03d} "
            f"best={generation_best_score:.3f} "
            f"mean={generation_mean:.3f} "
            f"elite_mean={elite_mean:.3f} "
            f"frozen_elite={frozen_elite_score:.3f} "
            f"value_loss={fitness_metrics.value_loss:.3f} "
            f"next_state_loss={fitness_metrics.next_state_loss:.3f}"
        )

        if generation in sample_labels:
            sample_episode = rollout_episode(best_weights, seed=args.seed + 3_000_000 + generation * 1000, capture_trace=True)
            if sample_episode.trace is not None:
                save_episode_trace(
                    output_dir / "episodes" / f"{sample_labels[generation]}_generation_{generation:03d}.json",
                    sample_episode.trace,
                )

        search = update_search(population, score_array, args.elite_frac)

    final_eval = rollout_episode(best_weights, seed=args.seed + 999_999, capture_trace=True)
    final_eval_score = final_eval.score
    if final_eval.trace is not None:
        save_episode_trace(output_dir / "episodes" / "final_eval.json", final_eval.trace)
        if args.export_gif:
            export_episode_gif(
                output_dir / "episodes" / "final_eval.json",
                output_dir / "episodes" / "final_eval.gif",
                args.gif_frame_duration_ms,
            )

    artifacts = ExperimentArtifacts(
        experiment_name="exp03_linear",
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
    return artifacts


def run_exp03_linear(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)
    artifacts = train_exp03_linear(args, output_dir)
    print()
    print("[exp03_linear] finished")
    print(f"[exp03_linear] best_train_score={artifacts.best_train_score:.3f}")
    print(f"[exp03_linear] frozen_elite_score={artifacts.frozen_elite_score:.3f}")
    print(f"[exp03_linear] final_eval_score={artifacts.final_eval_score:.3f}")
    print(f"[exp03_linear] metrics_path={output_dir / 'metrics.json'}")
    print(f"[exp03_linear] episode_dir={output_dir / 'episodes'}")
    if args.plot:
        print(f"[exp03_linear] plots_dir={output_dir}")
    if args.export_gif:
        print(f"[exp03_linear] gif_path={output_dir / 'episodes' / 'final_eval.gif'}")
