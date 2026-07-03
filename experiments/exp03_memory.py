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
    action_to_coords,
    action_to_label,
    count_discs,
    export_episode_gif,
    legal_moves,
    save_episode_trace,
    trace_frame,
)


@dataclass
class MemoryRecord:
    observation: np.ndarray
    action: int


@dataclass
class MemoryAgent:
    memory_ids: np.ndarray
    weights: np.ndarray
    k: int


@dataclass
class EpisodeEvaluation:
    score: float
    transitions: FitnessBatch
    avg_margin: float
    avg_top_vote_share: float
    avg_consulted_memories: float
    trace: EpisodeTrace | None = None


def build_memory_pool(seed: int, pool_episodes: int, max_memories: int) -> list[MemoryRecord]:
    rng = np.random.default_rng(seed)
    pool: list[MemoryRecord] = []
    for episode_idx in range(pool_episodes):
        env = OthelloVsGreedyEnv()
        observation, _ = env.reset(seed=seed + episode_idx)
        while len(pool) < max_memories:
            legal = legal_moves(env.board, BLACK)
            action = int(rng.choice(np.array(legal, dtype=np.int64)))
            next_observation, _, terminated, truncated, _ = env.step(action)
            pool.append(MemoryRecord(observation=observation.copy(), action=action))
            observation = next_observation
            if terminated or truncated:
                break
        if len(pool) >= max_memories:
            break
    return pool


def sample_memory_agent(
    rng: np.random.Generator,
    pool_size: int,
    min_refs: int,
    max_refs: int,
    k_neighbors: int,
) -> MemoryAgent:
    max_refs = max(1, min(max_refs, pool_size))
    min_refs = max(1, min(min_refs, max_refs))
    size = int(rng.integers(min_refs, max_refs + 1))
    memory_ids = rng.choice(pool_size, size=size, replace=False)
    weights = rng.uniform(-1.0, 1.0, size=size)
    return MemoryAgent(memory_ids=memory_ids, weights=weights, k=min(k_neighbors, size))


def crossover_agents(
    rng: np.random.Generator,
    parent_a: MemoryAgent,
    parent_b: MemoryAgent,
    pool_size: int,
    min_refs: int,
    max_refs: int,
) -> MemoryAgent:
    max_refs = max(1, min(max_refs, pool_size))
    min_refs = max(1, min(min_refs, max_refs))
    merged: dict[int, list[float]] = {}
    for memory_id, weight in zip(parent_a.memory_ids, parent_a.weights, strict=True):
        merged.setdefault(int(memory_id), []).append(float(weight))
    for memory_id, weight in zip(parent_b.memory_ids, parent_b.weights, strict=True):
        merged.setdefault(int(memory_id), []).append(float(weight))

    candidate_ids = list(merged.keys())
    rng.shuffle(candidate_ids)
    target_size = int(rng.integers(min_refs, max_refs + 1))
    child_ids = candidate_ids[:target_size]

    if len(child_ids) < target_size:
        available = [idx for idx in range(pool_size) if idx not in merged]
        if available:
            extra = rng.choice(np.array(available, dtype=np.int64), size=min(target_size - len(child_ids), len(available)), replace=False)
            child_ids.extend(int(x) for x in extra.tolist())

    child_weights = []
    for memory_id in child_ids:
        options = merged.get(memory_id)
        child_weights.append(float(np.mean(options)) if options else float(rng.uniform(-1.0, 1.0)))

    size = max(1, len(child_ids))
    return MemoryAgent(
        memory_ids=np.array(child_ids[:size], dtype=np.int64),
        weights=np.array(child_weights[:size], dtype=np.float64),
        k=min(parent_a.k, parent_b.k, size),
    )


def mutate_agent(
    rng: np.random.Generator,
    agent: MemoryAgent,
    pool_size: int,
    min_refs: int,
    max_refs: int,
    mutation_scale: float,
) -> MemoryAgent:
    max_refs = max(1, min(max_refs, pool_size))
    min_refs = max(1, min(min_refs, max_refs))
    memory_ids = agent.memory_ids.copy()
    weights = agent.weights.copy() + rng.normal(0.0, mutation_scale, size=agent.weights.shape[0])

    for idx in range(memory_ids.shape[0]):
        if rng.random() < 0.2:
            memory_ids[idx] = int(rng.integers(0, pool_size))

    unique_ids, unique_positions = np.unique(memory_ids, return_index=True)
    memory_ids = unique_ids
    weights = weights[unique_positions]

    if memory_ids.shape[0] < min_refs:
        missing = min_refs - memory_ids.shape[0]
        available = np.setdiff1d(np.arange(pool_size), memory_ids, assume_unique=False)
        replace = available.shape[0] < missing
        source = available if available.shape[0] > 0 else np.arange(pool_size)
        extra_ids = rng.choice(source, size=missing, replace=replace)
        extra_weights = rng.uniform(-1.0, 1.0, size=missing)
        memory_ids = np.concatenate([memory_ids, extra_ids.astype(np.int64)])
        weights = np.concatenate([weights, extra_weights.astype(np.float64)])

    if memory_ids.shape[0] > max_refs:
        keep_indices = rng.choice(memory_ids.shape[0], size=max_refs, replace=False)
        memory_ids = memory_ids[keep_indices]
        weights = weights[keep_indices]

    return MemoryAgent(
        memory_ids=memory_ids.astype(np.int64),
        weights=weights.astype(np.float64),
        k=min(agent.k, memory_ids.shape[0]),
    )


def _map_action_to_legal(action: int, legal_actions: list[int]) -> int:
    if action in legal_actions:
        return action
    if legal_actions == [PASS_ACTION]:
        return PASS_ACTION
    if action == PASS_ACTION:
        return legal_actions[0]
    action_row, action_col = action_to_coords(action)
    best_action = legal_actions[0]
    best_distance = 10**9
    for candidate in legal_actions:
        if candidate == PASS_ACTION:
            continue
        row, col = action_to_coords(candidate)
        distance = abs(row - action_row) + abs(col - action_col)
        if distance < best_distance or (distance == best_distance and candidate < best_action):
            best_action = candidate
            best_distance = distance
    return best_action


class MemoryBagPolicy:
    def __init__(self, memory_pool: list[MemoryRecord], agent: MemoryAgent) -> None:
        self.memory_pool = memory_pool
        self.agent = agent

    def act_with_info(self, observation: np.ndarray, legal_actions: list[int]) -> tuple[int, dict[str, float]]:
        refs = [self.memory_pool[int(memory_id)] for memory_id in self.agent.memory_ids]
        memory_obs = np.array([ref.observation for ref in refs], dtype=np.float64)
        memory_actions = np.array([ref.action for ref in refs], dtype=np.int64)
        distances = np.linalg.norm(memory_obs - observation, axis=1)
        k = max(1, min(self.agent.k, distances.shape[0]))
        nearest_indices = np.argpartition(distances, kth=k - 1)[:k]

        action_scores = {action: 0.0 for action in legal_actions}
        contributions: list[float] = []
        for idx in nearest_indices:
            mapped_action = _map_action_to_legal(int(memory_actions[idx]), legal_actions)
            contribution = float(self.agent.weights[idx] / (float(distances[idx]) + 1e-6))
            action_scores[mapped_action] += contribution
            contributions.append(abs(contribution))

        best_action = max(legal_actions, key=lambda action: (action_scores[action], -action))
        legal_score_values = np.array([action_scores[action] for action in legal_actions], dtype=np.float64)
        if legal_score_values.shape[0] > 1:
            top_two = np.sort(legal_score_values)[-2:]
            margin = float((top_two[-1] - top_two[-2]) / (np.abs(legal_score_values).sum() + 1e-6))
        else:
            margin = 1.0
        top_vote_share = float(max(contributions, default=1.0) / (sum(contributions) + 1e-6))
        return best_action, {
            "margin": margin,
            "top_vote_share": top_vote_share,
            "consulted_memories": float(k),
        }


def discounted_returns(rewards: list[float], gamma: float = 0.99) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = rewards[idx] + gamma * running
        returns[idx] = running
    return returns


def rollout_episode(
    memory_pool: list[MemoryRecord],
    agent: MemoryAgent,
    seed: int,
    capture_trace: bool = False,
) -> EpisodeEvaluation:
    env = OthelloVsGreedyEnv()
    policy = MemoryBagPolicy(memory_pool, agent)
    observation, _ = env.reset(seed=seed)

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    margins: list[float] = []
    top_vote_shares: list[float] = []
    consulted_memories: list[float] = []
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
        top_vote_shares.append(float(info["top_vote_share"]))
        consulted_memories.append(float(info["consulted_memories"]))

        if capture_trace:
            board_after = np.array(step_info["board_after"], dtype=np.int8).reshape(8, 8)
            frames.append(
                trace_frame(
                    board_after,
                    label=(
                        f"black {action_to_label(int(step_info['black_action']))}, "
                        f"white {action_to_label(int(step_info['opponent_action']))}"
                    ),
                    last_action=int(step_info["opponent_action"]) if int(step_info["opponent_action"]) != PASS_ACTION else int(step_info["black_action"]),
                    last_player="white" if int(step_info["opponent_action"]) != PASS_ACTION else "black",
                )
            )

        observation = next_observation
        if terminated or truncated:
            break

    transitions = FitnessBatch(
        features=np.column_stack([np.array(observations, dtype=np.float64), np.array(actions, dtype=np.float64)]),
        value_targets=discounted_returns(rewards).reshape(-1, 1),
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
        avg_top_vote_share=float(np.mean(top_vote_shares)),
        avg_consulted_memories=float(np.mean(consulted_memories)),
        trace=trace,
    )


def explainability_score(size: int, top_share: float, margin: float, avg_consulted: float, max_size: int) -> float:
    size_term = 1.0 - ((size - 1) / max(1, max_size - 1))
    consulted_term = 1.0 - ((avg_consulted - 1.0) / max(1.0, max_size - 1.0))
    return float(np.clip(0.35 * size_term + 0.25 * top_share + 0.2 * min(margin, 1.0) + 0.2 * consulted_term, 0.0, 1.0))


def compute_next_state_weight(args: argparse.Namespace, generation: int) -> float:
    if generation <= args.fitness_next_state_warmup:
        return 0.0
    progress = (generation - args.fitness_next_state_warmup) / max(1, args.generations - args.fitness_next_state_warmup)
    return float(progress * args.fitness_next_state_weight)


def evaluate_agent(memory_pool: list[MemoryRecord], agent: MemoryAgent, episodes: int, seed: int) -> float:
    scores: list[float] = []
    for episode_idx in range(episodes):
        scores.append(rollout_episode(memory_pool, agent, seed + episode_idx, capture_trace=False).score)
    return float(np.mean(scores))


def sample_generation_labels(total_generations: int) -> dict[int, str]:
    points = [1, max(1, (total_generations + 1) // 2), total_generations]
    labels = ["early", "mid", "late"]
    mapping: dict[int, str] = {}
    for generation, label in zip(points, labels, strict=True):
        mapping.setdefault(generation, label)
    return mapping


def train_exp03_memory(args: argparse.Namespace, output_dir: Path) -> ExperimentArtifacts:
    rng = np.random.default_rng(args.seed)
    memory_pool = build_memory_pool(args.seed, args.memory_pool_episodes, args.memory_pool_size)
    population = [
        sample_memory_agent(rng, len(memory_pool), args.min_memory_refs, args.max_memory_refs, args.memory_k)
        for _ in range(args.population)
    ]
    fitness_model = SimpleFitnessModel(input_dim=OBS_DIM + 1, hidden_dim=64, output_dim=OBS_DIM, seed=args.seed)
    replay = FitnessReplayBuffer()

    best_agent = population[0]
    best_train_score = float("-inf")
    frozen_elite_score = float("-inf")
    history: list[dict[str, float | int]] = []
    agent_rows: list[dict[str, float | int]] = []
    sample_labels = sample_generation_labels(args.generations)

    for generation in range(1, args.generations + 1):
        scores: list[float] = []
        batches: list[FitnessBatch] = []

        for idx, agent in enumerate(population):
            episode = rollout_episode(memory_pool, agent, args.seed + generation * 10_000 + idx * 100)
            scores.append(episode.score)
            batches.append(episode.transitions)
            size = int(agent.memory_ids.shape[0])
            top_share = float(np.max(np.abs(agent.weights)) / (np.abs(agent.weights).sum() + 1e-6))
            agent_rows.append(
                {
                    "generation": generation,
                    "agent_index": idx,
                    "score": episode.score,
                    "size": size,
                    "top_vote_share": top_share,
                    "decision_margin": episode.avg_margin,
                    "avg_consulted_memories": episode.avg_consulted_memories,
                    "explainability_score": explainability_score(
                        size,
                        max(top_share, episode.avg_top_vote_share),
                        episode.avg_margin,
                        episode.avg_consulted_memories,
                        args.max_memory_refs,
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
            best_agent = population[generation_best_idx]
            frozen_elite_score = evaluate_agent(memory_pool, best_agent, args.eval_episodes, args.seed + 2_000_000 + generation * 1000)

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
            f"[exp03_memory] generation={generation:03d} "
            f"best={generation_best_score:.3f} "
            f"mean={generation_mean:.3f} "
            f"elite_mean={elite_mean:.3f} "
            f"frozen_elite={frozen_elite_score:.3f} "
            f"value_loss={fitness_metrics.value_loss:.3f} "
            f"next_state_loss={fitness_metrics.next_state_loss:.3f}"
        )

        if generation in sample_labels:
            sample_episode = rollout_episode(memory_pool, best_agent, args.seed + 3_000_000 + generation * 1000, capture_trace=True)
            if sample_episode.trace is not None:
                save_episode_trace(
                    output_dir / "episodes" / f"{sample_labels[generation]}_generation_{generation:03d}.json",
                    sample_episode.trace,
                )

        next_population: list[MemoryAgent] = [population[idx] for idx in elite_indices]
        while len(next_population) < args.population:
            parent_a = population[int(rng.choice(elite_indices))]
            parent_b = population[int(rng.choice(elite_indices))]
            child = crossover_agents(
                rng,
                parent_a,
                parent_b,
                len(memory_pool),
                args.min_memory_refs,
                args.max_memory_refs,
            )
            child = mutate_agent(
                rng,
                child,
                len(memory_pool),
                args.min_memory_refs,
                args.max_memory_refs,
                args.memory_mutation_scale,
            )
            next_population.append(child)
        population = next_population[: args.population]

    final_eval = rollout_episode(memory_pool, best_agent, args.seed + 999_999, capture_trace=True)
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
        experiment_name="exp03_memory",
        best_train_score=best_train_score,
        frozen_elite_score=frozen_elite_score,
        final_eval_score=final_eval_score,
        best_agent_summary={
            "memory_count": int(best_agent.memory_ids.shape[0]),
            "memory_ids": best_agent.memory_ids.tolist(),
            "weights": best_agent.weights.tolist(),
            "k": int(best_agent.k),
        },
        history=history,
        agent_rows=agent_rows,
    )
    save_metrics(output_dir, artifacts)
    if args.plot:
        save_experiment_plots(output_dir, artifacts)
    return artifacts


def run_exp03_memory(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)
    artifacts = train_exp03_memory(args, output_dir)
    print()
    print("[exp03_memory] finished")
    print(f"[exp03_memory] best_train_score={artifacts.best_train_score:.3f}")
    print(f"[exp03_memory] frozen_elite_score={artifacts.frozen_elite_score:.3f}")
    print(f"[exp03_memory] final_eval_score={artifacts.final_eval_score:.3f}")
    print(f"[exp03_memory] metrics_path={output_dir / 'metrics.json'}")
    print(f"[exp03_memory] episode_dir={output_dir / 'episodes'}")
    if args.plot:
        print(f"[exp03_memory] plots_dir={output_dir}")
    if args.export_gif:
        print(f"[exp03_memory] gif_path={output_dir / 'episodes' / 'final_eval.gif'}")
