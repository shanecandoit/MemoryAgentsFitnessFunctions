# Memory Agents Fitness Functions

This repo explores a simple but opinionated research direction:

- evolve policies instead of backpropagating them directly
- compare a sparse linear baseline against a memory-bag agent
- train a separate fitness model with a value head now and a next-state head for world-model pressure
- treat explainability as a first-class metric alongside score

## Project Direction

The broader idea behind the repo is:

- agents can be treated as variable-sized bags of shared memories instead of only fixed parametric policies
- memory agents can act like weighted nearest-neighbor programs over a common experience pool
- fitness models can evolve into better learned evaluators by combining value prediction with next-state prediction
- later versions of the project may compare true environment reward, learned fitness, and hybrid ranking schemes

That vision is larger than what is fully implemented today, but the current experiments are built to test the main seams honestly.

For the latest interpretation of the completed sweeps and the prioritized research plan, see [`next.md`](next.md).

## Current Experiments

### `exp01-linear`

A sparse linear CartPole baseline.

- policy: 4 observation weights plus bias
- search: elite-driven evolutionary search
- explainability signals:
  - active weight count
  - top-weight share
  - average decision margin

### `exp01-memory`

A real memory-bag CartPole agent.

- shared memory pool is bootstrapped from random CartPole rollouts
- each agent is a variable-sized bag of references into that shared pool
- each reference has a scalar weight
- action selection uses nearest-memory voting over the agent's selected memories
- explainability signals:
  - memory count
  - average vote margin
  - average top-vote share
  - average consulted memories per action

### `compare-exp01`

Runs both experiments and writes side-by-side comparison plots.

This is the main command for asking questions like:

- does the memory agent outperform the linear baseline?
- what size/performance tradeoff does each representation show?
- do more explainable agents appear to pay a performance tax?

### `exp02-linear`, `exp02-memory`, and `compare-exp02`

`exp02` uses Gymnasium's LunarLander as a harder follow-up environment.

- environment id: `LunarLander-v3`
- observation size: 8
- action space: 4 discrete actions
- motivation: richer dynamics, harsher failures, and a better test for memory voting plus next-state prediction

### `exp03-linear`, `exp03-memory`, and `compare-exp03`

`exp03` uses an in-repo 8x8 Othello environment against a greedy white opponent.

- board size: `8x8`
- observation size: 66
- action space: 65 discrete actions
- actions: 64 board cells plus `pass`
- per-run trace artifacts: early, mid, late, and final episode JSON files
- motivation: legal-move masking, spatial decisions, and easier visual inspection of learned behavior

## Full-Sweep Evaluation Episodes

These animations show the final held-out evaluation episode from each full-sweep run. They are useful qualitative traces, but they are single episodes from seed `7`, not evidence of statistical robustness. See [`next.md`](next.md) for the quantitative results and their limitations.

### CartPole

| Sparse linear — final eval `284.6` | Memory bag — final eval `185.1` |
| --- | --- |
| ![Sparse linear CartPole final evaluation](outputs/sweeps/full/compare_exp01/linear/episodes/final_eval.gif) | ![Memory-bag CartPole final evaluation](outputs/sweeps/full/compare_exp01/memory/episodes/final_eval.gif) |

### LunarLander

| Sparse linear — final eval `-189.2` | Memory bag — final eval `-111.1` |
| --- | --- |
| ![Sparse linear LunarLander final evaluation](outputs/sweeps/full/compare_exp02/linear/episodes/final_eval.gif) | ![Memory-bag LunarLander final evaluation](outputs/sweeps/full/compare_exp02/memory/episodes/final_eval.gif) |

### Othello vs Greedy White

| Sparse linear — black `7`, white `57` | Memory bag — black `11`, white `53` |
| --- | --- |
| ![Sparse linear Othello final evaluation](outputs/sweeps/full/compare_exp03/linear/episodes/final_eval.gif) | ![Memory-bag Othello final evaluation](outputs/sweeps/full/compare_exp03/memory/episodes/final_eval.gif) |

## Fitness Model

Both experiments now train a tiny fitness model during evolution.

Inputs:

- current observation
- chosen action

Outputs:

- `value_head`: predicts discounted return from that state-action pair
- `next_state_head`: predicts the next CartPole observation

Current status:

- agent selection still uses true environment return
- the fitness model is trained in parallel as a learned evaluator
- next-state loss starts with a warmup and then ramps in over later generations

That means the repo now has the architecture seam for:

- value-only training early
- world-model pressure later
- future experiments where agent ranking can blend or compare true return vs learned fitness

## Explainability

Explainability is not treated as a vague future goal here. It is part of the experiment output.

Every run records:

- agent size
- performance
- explainability proxy score
- frozen elite performance
- individual agent performance across generations

Every plotted run can produce:

- `learning_curves.png`
- `individual_agents.png`
- `size_vs_performance.png`
- `explainability_vs_performance.png`
- `fitness_losses.png`

The explainability score is still a proxy, not a philosophical claim. Right now it rewards:

- smaller agents
- more concentrated decisions
- larger action margins
- fewer moving parts consulted per action

That is deliberate. We want a metric that is simple enough to inspect and argue with.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Box2D compatibility in `exp02`, prefer Python `3.13` over `3.14`.

Run the sparse linear baseline:

```bash
python main.py exp01-linear --plot
```

Run the memory-bag agent:

```bash
python main.py exp01-memory --plot
```

Run both and generate comparison plots:

```bash
python main.py compare-exp01 --plot --output-dir outputs/compare_exp01_run01
```

Run a preset sweep across all three compare experiments:

```bash
./run_sweep.sh
./run_sweep.sh medium
./run_sweep.sh full
```

The sweep script defaults to `short` and writes to `outputs/sweeps/<preset>/`.
Its `exp02` LunarLander preset is intentionally heavier than `exp01` and `exp03` because LunarLander usually needs more generations and a larger population to become competitive.
The `full` preset also saves final evaluation GIFs for supported runs under each experiment's `episodes/` directory.

Run the LunarLander follow-up:

```bash
python main.py exp02-linear --plot
python main.py exp02-memory --plot
python main.py compare-exp02 --plot --output-dir outputs/compare_exp02_run01
```

Run the Othello follow-up:

```bash
python main.py exp03-linear --plot
python main.py exp03-memory --plot
python main.py compare-exp03 --plot --output-dir outputs/compare_exp03_run01
```

Export a saved Othello episode as HTML or GIF:

```bash
python main.py export-exp03-episode --episode-path outputs/exp03_linear/episodes/final_eval.json --format html
python main.py export-exp03-episode --episode-path outputs/exp03_linear/episodes/late_generation_025.json --format gif
```

Backward-compatible alias:

```bash
python main.py exp01
```

## Output Layout

Single experiment runs write:

- `metrics.json`
- per-experiment plots
- optional `episodes/final_eval.gif` when `--export-gif` is enabled
- for `exp03`: `episodes/early_*.json`, `episodes/mid_*.json`, `episodes/late_*.json`, and `episodes/final_eval.json`

Comparison runs write:

- `linear/metrics.json`
- `linear/fitness_losses.png`
- `memory/metrics.json`
- `memory/fitness_losses.png`
- `compare_summary.json`
- shared comparison plots
- `compare_fitness_losses.png`

## LunarLander Dependency Note

`exp02` uses Gymnasium's Box2D environments. The Gymnasium docs currently document `LunarLander-v3` with an 8-dimensional observation and 4 discrete actions, and their examples call out installing `gymnasium[box2d]` for Box2D support. If the LunarLander commands fail because Box2D is missing, rerun:

```bash
pip install -r requirements.txt
```

`exp03` episode export uses Pillow. If the export command fails because `PIL` is missing, rerun:

```bash
pip install -r requirements.txt
```

## What Is Implemented vs Planned

Implemented now:

- sparse linear evolutionary baseline
- memory-bag agent with shared memory pool
- generation-by-generation plots
- side-by-side compare runner
- fitness model with value head and next-state head
- explainability metrics and plots
- Othello 8x8 follow-up with episode trace export

Planned next:

- multi-seed evaluation with paired environment seeds and uncertainty estimates
- separate selection, validation, and final-test seed sets
- held-out fitness-model evaluation and agent-ranking metrics
- richer memory-pool growth and pruning
- better mutation/crossover strategies for memory agents
- using the learned fitness model to rank or pre-rank agents
- stronger world-model training curricula
- deeper explanation traces for individual decisions
- partially observable experiments where temporal memory can provide a real advantage
- more explicit co-evolution ideas for fitness-model structure or ranking strategy

The current full-sweep results show large gaps between best training scores and final evaluation, especially in LunarLander and Othello. The immediate priority is therefore evaluation robustness rather than simply increasing population size or generation count. Current findings and proposed success criteria are documented in [`next.md`](next.md).

## Optional Idea To Explore Later

One promising extension is to save strong artifacts to disk and optionally use them to bootstrap future runs.

That could include:

- elite linear agents
- elite memory agents
- trained fitness-model weights
- snapshots of the shared memory pool

Why this might be useful:

- reduces cold-start cost on longer experiments
- makes it easier to continue from a good checkpoint
- allows “hall of fame” style comparisons across runs
- creates a path toward curriculum-style training instead of always restarting from scratch

Why it should stay optional:

- fresh runs are still the cleanest way to compare experiments fairly
- bootstrapping from saved artifacts can hide whether the current setup is genuinely robust
- checkpoint reuse introduces extra bookkeeping and reproducibility questions

If we add this later, it should probably be behind explicit CLI flags such as:

- `--load-elite-agent`
- `--load-fitness-model`
- `--save-checkpoints`

That way we can keep the default workflow simple and honest, while still enabling warm-start experiments when we want them.
