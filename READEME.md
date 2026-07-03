
# Agents as Genetic Programs of Memories Evaluated by Fitness Functions

## Repo Scaffold

This repo now includes a minimal experiment scaffold:

* `main.py`
  CLI entrypoint for running experiments.
* `experiments/`
  Package for individual experiments.
* `experiments/exp01_cartpole.py`
  A very small CartPole baseline using an evolutionary search over a linear policy.
* `requirements.txt`
  Python dependencies for the baseline.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py exp01
```

## `exp01`: Simple CartPole Baseline

The first experiment is intentionally small and boring on purpose. It gives us:

* a known-good Gym environment
* a tiny policy representation
* a simple evolutionary optimization loop
* a clean place to later swap in the memory-agent idea

Current policy:

* input: the 4 CartPole observation values
* model: linear weights plus bias
* output: action `0` or `1`

Current optimizer:

* sample a population of candidate weight vectors
* evaluate each one over several episodes
* keep the top fraction as elites
* update the sampling distribution from those elites

Example runs:

```bash
python3 main.py exp01
python3 main.py exp01 --generations 50 --population 128
python3 main.py exp01 --render
python3 main.py exp01 --plot --output-dir outputs/exp01_run01
```

Plots and metrics:

* `metrics.json`
  Raw run metrics for later analysis.
* `learning_curves.png`
  Population average, generation best, elite average, and frozen elite.
* `individual_agents.png`
  Scatter of every sampled agent score across generations.
* `size_vs_performance.png`
  Active-weight count vs score, useful as a first proxy for agent size.

## Where To Extend Next

Natural next steps from this scaffold:

* replace the linear policy with a memory-bag policy
* add a shared memory pool object
* separate agent evolution from fitness-function evolution
* save checkpoints and hall-of-fame agents
* log scores per generation for plotting

We collect states as a set of memories.
Agents are a bag of memories each with a weight from -1 to 1.
Agents act like knn functions over these memories.
Agents can be bigger or smaller bags of references to this common memory set.
Agents decide what to do by looking up their current state and acting according to their weights.
Agents exist as a population and can have selction, crossover, mutation, etc.
Lowest performing agent fall out and champions are frozen and preserved in a hall of fame.

We also have fitness functions that are differenly sized NN that score and rank each agent.
We compare these fitness functions by perf/time.
The best fitness functions are cloned and given another small random FC layer.
champion fitness functions are also frozen.

Fitness functions have a value head and a next_state head.
So that they learn to model the environment.
At first we only care about the error of their value head, but after
several rounds of cloning we increase the error rate on their next_state head.

These fitness functions are compared against the actual environment.

---

You want to restructure and refine your README for a Reinforcement Learning experiment that combines evolutionary algorithms, a global memory pool, and evolving Neural Network fitness functions, while also brainstorming suitable environment ideas.

---

## Agents as Genetic Programs of Memories Evaluated by Fitness Functions

This project explores a hybrid reinforcement learning architecture that combines [[EvolutionaryAlgorithms]] with [[MemoryAugmentedNeuralNetworks]] and dynamic [[ModelBasedRL]] fitness functions.

The core architecture decouples an agent's policy from explicit parametric model weights, relying instead on an evolving composition of shared global memories evaluated by a population of predictive neural networks.

---

### Core Architecture

#### 1. Agent Representation & Policy

* **Global Memory Pool**: The system maintains a master set of states collected across episodes, serving as a global experience repository.
* **Agents as Subsets**: Each individual agent is defined as a variable-sized "bag of memories"—a collection of pointers to specific states in the global pool, where each pointer is assigned a weight between -1 and 1.
* **KNN Decision Making**: To select an action, an agent performs a K-Nearest Neighbors lookup to compare its current state against its internal subset of memories, modulating the output based on its assigned weights.
* **Evolutionary Mechanics**: Agents form a population subjected to genetic operators such as selection, crossover, and mutation. Low-performing agents are culled, while top-tier champions are preserved in a Hall of Fame.

#### 2. Evolving Fitness Functions

* **Neural Network Estimators**: Instead of using raw environment rewards directly, agents are scored and ranked by a population of Neural Networks of varying architectures.
* **Architecture Evolution**: These fitness functions are evaluated based on performance-to-time efficiency. The highest-performing networks are cloned and structurally augmented by appending small, random Fully Connected layers.
* **Multi-Task Objectives**: Each fitness network features two distinct output heads:
* **Value Head**: Predicts the expected return or utility of an agent's strategy.
* **Next-State Head**: Predicts environment dynamics to build a world model.


* **Curriculum Learning**: Initial training generations strictly optimize for Value Head accuracy. Over subsequent cloning cycles, the loss function shifts to heavily weight the accuracy of the Next-State Head, forcing the fitness functions to ground their evaluations in true environmental dynamics.

---

### Conceptual Connections & Prior Art

Your architecture intersects with several prominent paradigms in AI research:

* **Episodic Control & KNN Policies**: Using raw states as a policy baseline mirrors **Model-Free Episodic Control**. Your approach iterates on this by making the memory selection evolutionary rather than using an recency-based or count-based cache.
* **Genetic Programming (GP)**: Representing agents as variable-length combinations of primitives (in this case, memories and weights) is highly reminiscent of Linear Genetic Programming, where the program instructions are retrievals from memory.
* **Co-evolutionary Systems**: Because both your agent population and your fitness estimators are evolving simultaneously, this falls under **Co-evolutionary Algorithms**. The fitness networks act as an evolving critic, similar to a GAN framework but optimized via structural evolution.

---

### Proposed Environment Ideas

To effectively validate this architecture, the ideal environment needs a low-dimensional state space (to keep KNN lookups fast) but complex temporal dynamics (to challenge the Next-State prediction head).

#### 1. Continuous Control Cartpole Variants

* **Why it fits**: Low state-dimensionality ensures the global memory pool remains highly scannable.
* **The Twist**: Use a version where the gravity or cart mass changes subtly every few episodes. This will explicitly test whether the fitness functions can adapt their Next-State heads to shifting dynamics, and whether the agent population can swap memory references to adjust.

#### 2. Gridworld with Latent Rules (e.g., Minigrid)

* **Why it fits**: States can be compressed into small, discrete embeddings.
* **The Twist**: A maze where certain colored tiles change their reward value based on a hidden global step counter. The fitness networks will have to learn the latent environmental rules to accurately predict the next state and value, while agents must hold a diverse enough bag of memories to navigate the phase shifts.

#### 3. Resource Allocation Supply Chain

* **Why it fits**: Simulates a system where actions have delayed, compounding effects on the environment state.
* **The Twist**: A simple stock management sim where inventory decays or market demand shifts. This provides a clean gradient of complexity for the fitness networks to predict future states while testing if the KNN memory agents can find specific historical benchmarks to guide their buying/selling thresholds.

---

### Summary

This framework leverages [[EvolutionaryAlgorithms]] to optimize non-parametric policies alongside co-evolving [[ModelBasedRL]] fitness networks. By shifting the objective from pure value estimation to predictive world-modeling, the architecture forces the evaluation metrics to scale alongside agent complexity.

## Notes:

- Use python 3.13 and not 3.14 for box2d compatibility.
