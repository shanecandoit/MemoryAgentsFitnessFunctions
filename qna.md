# Q&A

## What is this project trying to do?

This project explores agents that are evolved rather than directly trained with gradient descent.

The main idea is:

- compare a simple sparse linear policy against a memory-based policy
- evaluate both in the same environment
- train a separate fitness model that learns to predict value and eventually environment dynamics
- treat explainability as a real design constraint, not an afterthought

In short, this repo is asking whether we can build agents that are competitive, inspectable, and structurally simple.

## What is the main research question?

The central question is:

Can a policy built from a bag of memories be competitive with a standard linear baseline while being easier to inspect and reason about?

There is also a second question:

Can a learned fitness model become good enough to help evaluate agents, first through value prediction and later through next-state prediction as a lightweight world model?

## Why not just use a normal neural network policy?

A normal neural policy can work well, but it is often harder to inspect at the decision level.

This repo is intentionally interested in policies that are easier to explain:

- a sparse linear policy can be understood through a handful of active weights
- a memory-bag policy can be understood through which memories were consulted and how they voted

That makes it easier to study the tradeoff between performance and interpretability.

## Why start with CartPole?

CartPole is small, cheap, and familiar.

That makes it a good first environment for:

- fast iteration
- debugging the evolutionary loop
- comparing policy representations cleanly
- training a small value-plus-next-state fitness model without too much noise

The point of CartPole here is not novelty. It is control and clarity.

## What is the linear baseline?

The linear baseline is a sparse policy over the CartPole observation.

It uses:

- 4 observation features
- 1 bias term
- a binary action decision

The policy is evolved as a population of candidates. Each candidate is scored in the environment, elites are preserved, and the sampling distribution is updated from the better candidates.

## What is the memory-bag agent?

The memory-bag agent uses a shared pool of stored experiences.

Each agent is:

- a variable-sized set of references into that shared memory pool
- one scalar weight per referenced memory

When the agent sees the current observation, it:

- compares the current observation to its selected memories
- finds the nearest ones
- lets those memories vote for the action
- uses weights and distance to decide the final action

This is meant to be more inspectable than a dense policy because we can ask which memories were involved in a decision.

## Why use a shared memory pool instead of private memories per agent?

A shared pool gives the project a clean separation between:

- the experience bank
- the agent-specific selection of useful memories

That matters because it lets evolution focus on which memories to keep and how to weight them, rather than forcing every agent to rebuild its own experience store from scratch.

It also makes comparisons between agents easier because they draw from the same raw material.

## What does “fitness function” mean in this repo?

Here, a fitness function is a learned evaluator model that tries to understand the quality of state-action behavior.

Right now it is trained alongside the evolutionary search, but agent ranking still uses true environment return.

That means the fitness model is currently being developed as a learned critic without fully replacing the environment-based score yet.

## What are the value head and next-state head?

The fitness model has two outputs:

- value head: predicts expected return from a state-action example
- next-state head: predicts the next observation

The value head helps the model learn which situations are promising.

The next-state head pushes the model toward understanding environment dynamics, which is the first step toward a world-model-style evaluator.

## Why not train the next-state head strongly from the start?

Because the project wants a curriculum.

Early on, the goal is to learn a useful notion of value.

Later, the next-state loss is ramped up so the model is pushed to ground its judgments in actual environment dynamics instead of only learning a shallow reward shortcut.

This staged approach is meant to keep the early learning problem simpler while still moving toward a more model-based evaluator.

## Is the learned fitness model already choosing which agents survive?

Not yet.

At the moment:

- the environment return is still the real selection signal
- the fitness model is trained in parallel
- its losses are logged and plotted so we can see whether it is learning something useful

This is intentional. It keeps the project honest while the learned evaluator is still immature.

## Why keep linear and memory agents in separate experiments?

Because mixed populations would blur the results too early.

Separate experiments make it easier to answer:

- is one representation actually stronger?
- is one more explainable?
- does one scale better with agent size?

Once those basics are clear, more coupled experiments can make sense.

## What does “explainability” mean here?

It means we want agents whose decisions can be inspected in a way a human can follow.

That does not mean perfect formal interpretability. It means the project values signals like:

- smaller structures
- sparser active components
- concentrated decisions instead of diffuse ones
- visible decision margins
- traceable memory votes

The project uses proxy metrics for this because “explainability” is too vague if it is not operationalized.

## How is explainability measured right now?

Each experiment logs an explainability proxy score.

For linear agents, that score is influenced by:

- active weight count
- top-weight share
- decision margin

For memory agents, that score is influenced by:

- memory count
- top-vote share
- consulted memory count
- decision margin

These are not final metrics. They are first-pass measurable signals that make the tradeoff discussable.

## Why compare explainability against performance directly?

Because that is one of the real tensions in the project.

If the most interpretable agents always perform much worse, that matters.

If some agents are both simple and strong, that matters even more.

The project is not only trying to maximize score. It is trying to see what kinds of structures remain understandable without giving up too much capability.

## What plots should I expect from a run?

Single-experiment runs can produce:

- learning curves
- individual agent performance scatter
- size vs performance
- explainability vs performance
- fitness-model loss plots

Comparison runs can produce:

- linear vs memory learning curves
- linear vs memory size/performance comparison
- linear vs memory explainability/performance comparison

These plots are meant to make the project easier to reason about, not just prettier to present.

## What is the role of the frozen elite?

The frozen elite is the best-so-far agent that gets reevaluated separately.

This helps answer an important question:

Is the search actually improving, or are we just seeing noisy generation winners?

Tracking the frozen elite gives a more stable signal than only looking at generation-best scores.

## Why is agent size important?

Agent size is one of the simplest complexity controls in the project.

For linear agents, size is roughly active parameter count.

For memory agents, size is memory reference count.

That gives us a concrete way to ask:

- do larger agents perform better?
- are smaller agents easier to explain?
- where is the sweet spot between complexity and reward?

## What is implemented today?

Today the repo includes:

- a sparse linear evolutionary baseline
- a memory-bag evolutionary agent
- a shared CartPole evaluation setup
- a comparison runner that executes both
- a small fitness model with value and next-state heads
- plotting and JSON metrics output
- explainability-oriented logging

## What is not implemented yet?

Important future work still includes:

- using the learned fitness model to directly influence survival
- stronger co-evolution of multiple fitness models
- better memory-pool growth and pruning strategies
- richer explanation traces for individual memory-agent decisions
- harder environments beyond CartPole

So the architecture is underway, but not complete.

## What is the project’s motivation in one sentence?

Build agents that are good enough to matter, simple enough to inspect, and evaluated by learned models that gradually become more grounded in the dynamics of the world.
