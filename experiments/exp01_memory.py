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


def build_memory_pool(
    seed: int,
    pool_episodes: int,
    max_memories: int,
) -> list[MemoryRecord]:
    rng = np.random.default_rng(seed)
    env = make_env(render=False)
    pool: list[MemoryRecord] = []
    try:
        for episode_idx in range(pool_episodes):
            observation, _ = env.reset(seed=seed + episode_idx)
            while len(pool) < max_memories:
                action = int(rng.integers(0, 2))
                next_observation, _, terminated, truncated, _ = env.step(action)
                pool.append(
                    MemoryRecord(observation=observation.copy(), action=action)
                )
                observation = next_observation
                if terminated or truncated:
                    break
            if len(pool) >= max_memories:
                break
    finally:
        env.close()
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
            extra = rng.choice(
                np.array(available, dtype=np.int64),
                size=min(target_size - len(child_ids), len(available)),
                replace=False,
            )
            child_ids.extend(int(x) for x in extra.tolist())

    child_weights = []
    for memory_id in child_ids:
        options = merged.get(memory_id)
        if options:
            child_weights.append(float(np.mean(options)))
        else:
            child_weights.append(float(rng.uniform(-1.0, 1.0)))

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


class MemoryBagPolicy:
    def __init__(self, memory_pool: list[MemoryRecord], agent: MemoryAgent) -> None:
        self.memory_pool = memory_pool
        self.agent = agent

    def act_with_info(self, observation: np.ndarray) -> tuple[int, dict[str, float]]:
        refs = [self.memory_pool[int(memory_id)] for memory_id in self.agent.memory_ids]
        memory_obs = np.array([ref.observation for ref in refs], dtype=np.float64)
        memory_actions = np.array([ref.action for ref in refs], dtype=np.int64)
        distances = np.linalg.norm(memory_obs - observation, axis=1)
        k = max(1, min(self.agent.k, distances.shape[0]))
        nearest_indices = np.argpartition(distances, kth=k - 1)[:k]

        score_0 = 0.0
        score_1 = 0.0
        contributions: list[float] = []

        for idx in nearest_indices:
            distance = float(distances[idx])
            contribution = float(self.agent.weights[idx] / (distance + 1e-6))
            contributions.append(abs(contribution))
            if int(memory_actions[idx]) == 0:
                score_0 += contribution
            else:
                score_1 += contribution

        action = int(score_1 >= score_0)
        total = abs(score_0) + abs(score_1) + 1e-6
        margin = abs(score_1 - score_0) / total
        top_vote_share = max(contributions) / (sum(contributions) + 1e-6)
        return action, {
            "margin": float(margin),
            "top_vote_share": float(top_vote_share),
            "consulted_memories": float(k),
        }


def discounted_returns(rewards: list[float], gamma: float = 0.99) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = rewards[idx] + gamma * running
        returns[idx] = running
    return returns


def rollout_memory_episode(
    memory_pool: list[MemoryRecord],
    agent: MemoryAgent,
    seed: int,
    render: bool = False,
) -> EpisodeEvaluation:
    env = make_env(render=render)
    policy = MemoryBagPolicy(memory_pool, agent)
    observation, _ = env.reset(seed=seed)

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    margins: list[float] = []
    top_vote_shares: list[float] = []
    consulted_memories: list[float] = []

    try:
        while True:
            action, info = policy.act_with_info(observation)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            observations.append(observation.copy())
            actions.append(action)
            rewards.append(float(reward))
            next_observations.append(next_observation.copy())
            margins.append(float(info["margin"]))
            top_vote_shares.append(float(info["top_vote_share"]))
            consulted_memories.append(float(info["consulted_memories"]))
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
        avg_top_vote_share=float(np.mean(top_vote_shares)),
        avg_consulted_memories=float(np.mean(consulted_memories)),
    )


def export_memory_episode_gif(
    memory_pool: list[MemoryRecord],
    agent: MemoryAgent,
    seed: int,
    output_path: Path,
    frame_duration_ms: int,
) -> None:
    env = make_env(capture_rgb=True)
    policy = MemoryBagPolicy(memory_pool, agent)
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


def evaluate_memory_agent(
    memory_pool: list[MemoryRecord],
    agent: MemoryAgent,
    episodes: int,
    seed: int,
    render: bool,
) -> float:
    scores: list[float] = []
    for episode_idx in range(episodes):
        episode = rollout_memory_episode(
            memory_pool,
            agent,
            seed=seed + episode_idx,
            render=render,
        )
        scores.append(episode.score)
    return float(np.mean(scores))


def explainability_score(
    size: int,
    top_vote_share: float,
    margin: float,
    avg_consulted_memories: float,
    max_size: int,
) -> float:
    size_term = 1.0 - ((size - 1) / max(1, max_size - 1))
    consultation_term = 1.0 - ((avg_consulted_memories - 1.0) / max(1.0, max_size - 1.0))
    return float(
        np.clip(
            0.35 * size_term
            + 0.35 * top_vote_share
            + 0.15 * consultation_term
            + 0.15 * min(margin, 1.0),
            0.0,
            1.0,
        )
    )


def compute_next_state_weight(args: argparse.Namespace, generation: int) -> float:
    if generation <= args.fitness_next_state_warmup:
        return 0.0
    progress = (generation - args.fitness_next_state_warmup) / max(
        1, args.generations - args.fitness_next_state_warmup
    )
    return float(progress * args.fitness_next_state_weight)


def train_memory_experiment(args: argparse.Namespace, output_dir: Path) -> ExperimentArtifacts:
    rng = np.random.default_rng(args.seed)
    memory_pool = build_memory_pool(
        seed=args.seed,
        pool_episodes=args.memory_pool_episodes,
        max_memories=args.memory_pool_size,
    )
    fitness_model = SimpleFitnessModel(input_dim=5, hidden_dim=16, output_dim=4, seed=args.seed)
    replay = FitnessReplayBuffer()

    population = [
        sample_memory_agent(
            rng,
            pool_size=len(memory_pool),
            min_refs=args.min_memory_refs,
            max_refs=args.max_memory_refs,
            k_neighbors=args.memory_k,
        )
        for _ in range(args.population)
    ]

    best_agent = population[0]
    best_train_score = float("-inf")
    frozen_elite_score = float("-inf")
    history: list[dict[str, float | int]] = []
    agent_rows: list[dict[str, float | int]] = []

    for generation in range(1, args.generations + 1):
        scores: list[float] = []
        batches: list[FitnessBatch] = []
        generation_eval: list[EpisodeEvaluation] = []

        for idx, agent in enumerate(population):
            episode = rollout_memory_episode(
                memory_pool,
                agent,
                seed=args.seed + generation * 10_000 + idx * 100,
            )
            scores.append(episode.score)
            batches.append(episode.transitions)
            generation_eval.append(episode)
            size = int(agent.memory_ids.shape[0])
            row_explainability = explainability_score(
                size=size,
                top_vote_share=episode.avg_top_vote_share,
                margin=episode.avg_margin,
                avg_consulted_memories=episode.avg_consulted_memories,
                max_size=args.max_memory_refs,
            )
            agent_rows.append(
                {
                    "generation": generation,
                    "agent_index": idx,
                    "score": episode.score,
                    "size": size,
                    "top_vote_share": episode.avg_top_vote_share,
                    "decision_margin": episode.avg_margin,
                    "avg_consulted_memories": episode.avg_consulted_memories,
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
        generation_mean = float(score_array.mean())
        elite_mean = float(score_array[elite_indices].mean())

        if generation_best_score > best_train_score:
            best_train_score = generation_best_score
            best_agent = population[generation_best_idx]
            frozen_elite_score = evaluate_memory_agent(
                memory_pool,
                best_agent,
                episodes=args.eval_episodes,
                seed=args.seed + 2_000_000 + generation * 1_000,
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
            f"[exp01_memory] generation={generation:03d} "
            f"best={generation_best_score:.2f} "
            f"mean={generation_mean:.2f} "
            f"elite_mean={elite_mean:.2f} "
            f"frozen_elite={frozen_elite_score:.2f} "
            f"value_loss={fitness_metrics.value_loss:.3f} "
            f"next_state_loss={fitness_metrics.next_state_loss:.3f}"
        )

        elites = [population[idx] for idx in elite_indices]
        next_population: list[MemoryAgent] = [population[idx] for idx in elite_indices]
        while len(next_population) < args.population:
            parent_a = elites[int(rng.integers(0, len(elites)))]
            parent_b = elites[int(rng.integers(0, len(elites)))]
            child = crossover_agents(
                rng,
                parent_a,
                parent_b,
                pool_size=len(memory_pool),
                min_refs=args.min_memory_refs,
                max_refs=args.max_memory_refs,
            )
            child = mutate_agent(
                rng,
                child,
                pool_size=len(memory_pool),
                min_refs=args.min_memory_refs,
                max_refs=args.max_memory_refs,
                mutation_scale=args.memory_mutation_scale,
            )
            next_population.append(child)
        population = next_population[: args.population]

    final_eval_score = evaluate_memory_agent(
        memory_pool,
        best_agent,
        episodes=args.eval_episodes,
        seed=args.seed + 999_999,
        render=args.render,
    )

    artifacts = ExperimentArtifacts(
        experiment_name="exp01_memory",
        best_train_score=best_train_score,
        frozen_elite_score=frozen_elite_score,
        final_eval_score=final_eval_score,
        best_agent_summary={
            "memory_count": int(best_agent.memory_ids.shape[0]),
            "memory_ids": best_agent.memory_ids.tolist(),
            "weights": best_agent.weights.tolist(),
            "k_neighbors": int(best_agent.k),
        },
        history=history,
        agent_rows=agent_rows,
    )
    save_metrics(output_dir, artifacts)
    if args.plot:
        save_experiment_plots(output_dir, artifacts)
    if args.export_gif:
        export_memory_episode_gif(
            memory_pool,
            best_agent,
            seed=args.seed + 999_999,
            output_path=output_dir / "episodes" / "final_eval.gif",
            frame_duration_ms=args.gif_frame_duration_ms,
        )
    return artifacts


def run_exp01_memory(args: argparse.Namespace) -> None:
    output_dir = ensure_output_dir(args.output_dir)
    artifacts = train_memory_experiment(args, output_dir)
    print()
    print("[exp01_memory] finished")
    print(f"[exp01_memory] best_train_score={artifacts.best_train_score:.2f}")
    print(f"[exp01_memory] frozen_elite_score={artifacts.frozen_elite_score:.2f}")
    print(f"[exp01_memory] final_eval_score={artifacts.final_eval_score:.2f}")
    print(f"[exp01_memory] metrics_path={output_dir / 'metrics.json'}")
    if args.plot:
        print(f"[exp01_memory] plots_dir={output_dir}")
    if args.export_gif:
        print(f"[exp01_memory] gif_path={output_dir / 'episodes' / 'final_eval.gif'}")
