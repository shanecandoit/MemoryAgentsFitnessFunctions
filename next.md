# Current Findings and Next Experiments

## Project Status

The repository is now a functional research prototype with:

- sparse linear and memory-bag evolutionary agents
- CartPole, LunarLander, and an in-repo 8x8 Othello environment
- a learned fitness model with value and next-state heads
- explainability metrics and comparison plots
- short, medium, and full sweep presets
- JSON episode traces and optional GIF export

The implementation is broad enough to expose the main research bottlenecks, but the current results do not yet show that memory agents reliably outperform sparse linear agents.

## Findings So Far

The full sweep produced the following headline results:

| Environment | Linear best train | Linear final eval | Memory best train | Memory final eval |
| --- | ---: | ---: | ---: | ---: |
| CartPole | 500.0 | 284.6 | 500.0 | 185.1 |
| LunarLander | 186.0 | -189.2 | 283.9 | -111.1 |
| Othello | 1.875 | -1.781 | 1.984 | -1.656 |

These results come from one search seed (`7`) at each compute preset. The presets vary the compute budget; they are not independent replications. The numbers should therefore be treated as observations rather than statistical evidence.

### CartPole

The linear agent is currently the strongest and most consistent CartPole representation. It beat the memory agent at the short, medium, and full budgets.

The memory agent did reach a final evaluation score of `400.3` in the medium run, but fell to `185.1` in the full run. More compute is therefore not producing reliable monotonic improvement.

### LunarLander

LunarLander produced the most interesting weak result. The full memory run reached a best training score of `283.9`, higher than the full linear run's `186.0`, but its final evaluation was `-111.1`.

This suggests that the representation can discover apparently strong behavior, but the evolutionary selection protocol is promoting candidates that do not generalize to new episode seeds. The linear agent shows the same issue and fell from `186.0` in training to `-189.2` in final evaluation.

### Othello

Both representations found positive-scoring training episodes but lost their final games against the greedy white opponent. The full final games ended:

- linear: black `7`, white `57`
- memory: black `11`, white `53`

Othello also contains a representation-specific design choice worth isolating: the linear policy masks illegal actions, while the memory policy maps a remembered illegal action to the nearest legal board coordinate. That mapping acts as a hand-designed spatial prior and may materially affect the comparison.

### Fitness Model

The next-state head shows evidence of learning environment dynamics. In the full runs:

- CartPole linear next-state loss fell from about `0.338` to `0.133`
- Othello linear next-state loss fell from about `2.912` to `0.598`

The value head is less convincing. LunarLander value losses remain very large, and some memory-agent value losses worsen over a run. More importantly, all reported losses are in-sample training losses. There is no held-out loss, ranking correlation, or top-agent recall measurement yet.

The learned model is still observational: it does not influence survival or ranking, and its parameters are not saved after a run.

## Main Interpretation

The immediate bottleneck is evaluation robustness rather than insufficient sweep size.

LunarLander and Othello score each training candidate on a single rollout. Selecting the maximum from many noisy candidates creates a strong winner's-curse effect. Even CartPole, which uses multiple training episodes, shows a large gap between best training and final evaluation.

There is also an important conceptual boundary around the word "memory." The current memory-bag policy performs nearest-neighbor lookup against stored observations. It does not retain a temporal hidden state or reason over an episode history. Because the current environments expose essentially Markov observations, the experiments test case-based policy representations rather than whether temporal memory helps under partial observability.

## Recommended Experiment Order

### 1. Establish a Robust Evaluation Protocol

This is the prerequisite for interpreting every later experiment.

- run at least 10 independent search seeds
- use paired environment seeds for linear and memory comparisons
- score candidates on multiple training rollouts in every environment
- keep selection seeds separate from final test seeds
- reevaluate the current best agent regularly on a fixed validation seed set
- report mean, median, standard deviation, confidence intervals, and per-seed results
- distinguish clearly between training winner, validation-selected agent, and final test score

The primary outcome is whether the apparent representation differences survive replication.

### 2. Validate and Use the Learned Fitness Model

Before allowing the fitness model to affect evolution, add held-out measurements:

- value mean-squared error on unseen transitions
- Spearman correlation between predicted and true agent rankings
- top-k recall for identifying strong candidates
- calibration plots across return ranges

Then compare ranking strategies:

- true environment return only
- learned-fitness pre-ranking followed by environment evaluation of the top fraction
- a hybrid score with a tunable learned-fitness weight
- an ablation with the next-state loss disabled

The main metric should be final performance as a function of environment interactions consumed.

### 3. Improve and Ablate the Memory Pool

The fixed pool bootstrapped from random rollouts is likely a major limitation. Compare:

- the current fixed random-rollout pool
- a pool populated from elite trajectories
- online reservoir sampling during evolution
- novelty-based additions
- usage- or redundancy-based pruning
- balanced action coverage

Run controlled sweeps over memory-reference count and neighbor count while holding the evaluation budget constant.

### 4. Test Memory Where History Matters

Add a genuinely partially observable task, such as masked-velocity or flickering CartPole. Compare:

- a reactive linear baseline
- the current observation-only memory lookup
- memories augmented with recent observations and actions
- a small recurrent baseline

This experiment would determine whether the project needs temporal memory machinery and whether inspectable memory traces can provide an advantage over reactive policies.

### 5. Isolate Othello Design Choices

Compare the current nearest-legal-coordinate mapping against:

- exact-action voting only
- legal-action filtering before neighbor voting
- random legal fallback
- learned or board-symmetry-aware action mapping

Also evaluate against multiple opponents and deterministic opponent seeds. A single greedy opponent is useful for debugging but too narrow for a general Othello conclusion.

## Engineering Work Still Needed

- automated unit tests for environment transitions, policy action selection, mutation, crossover, and fitness-model gradients
- integration tests for every CLI command and output schema
- multi-seed sweep orchestration and aggregate reports
- saved agent, memory-pool, and fitness-model checkpoints
- bounded or sampled replay buffers for longer experiments
- decision-level explanation traces showing consulted memories, distances, votes, and weights
- explicit experiment configuration saved alongside each metrics file
- output-directory lifecycle and versioning conventions

## Near-Term Success Criteria

The next phase should be considered successful when:

1. linear and memory results are reported across multiple independent seeds with uncertainty
2. training, validation, and final-test performance no longer show unexplained large gaps
3. the fitness model demonstrates held-out ranking ability or is shown not to provide it
4. at least one memory-pool strategy beats the fixed random pool under the same interaction budget
5. a partially observable experiment establishes whether temporal memory is necessary

Until then, larger one-seed sweeps should be treated primarily as debugging runs rather than evidence for or against the core hypothesis.
