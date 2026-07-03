# Memory Agents Fitness Functions

This repo explores a simple but opinionated research direction:

- evolve policies instead of backpropagating them directly
- compare a sparse linear baseline against a memory-bag agent
- train a separate fitness model with a value head now and a next-state head for world-model pressure
- treat explainability as a first-class metric alongside score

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

Backward-compatible alias:

```bash
python main.py exp01
```

## Output Layout

Single experiment runs write:

- `metrics.json`
- per-experiment plots

Comparison runs write:

- `linear/metrics.json`
- `memory/metrics.json`
- `compare_summary.json`
- shared comparison plots

## What Is Implemented vs Planned

Implemented now:

- sparse linear evolutionary baseline
- memory-bag agent with shared memory pool
- generation-by-generation plots
- side-by-side compare runner
- fitness model with value head and next-state head
- explainability metrics and plots

Planned next:

- richer memory-pool growth and pruning
- better mutation/crossover strategies for memory agents
- using the learned fitness model to rank or pre-rank agents
- stronger world-model training curricula
- deeper explanation traces for individual decisions
