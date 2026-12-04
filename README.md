# Morphing Rovers – ESA Space Optimisation Competition (SpOC 2)

This project solves the **Morphing Rovers** problem of ESA's Space Optimisation Competition 2 (GECCO 2023): design a
rover that can change its shape and the neural network that drives it, so that it reaches 30 samples on Mars-like
terrain as fast as possible.

**Best result: fitness 1.6691** (lower is better), obtained with seed 16 out of 24 seeds run on Kaggle.

Official links: [challenge description](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/About) ·
[problem page and leaderboard](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/p/morphing-rovers) ·
[official repository](https://github.com/esa/SpOC2)

The project builds on the solution of team ML Actonauts, 2nd overall in the competition (fitness 2.0211).

---

## 1. The problem in short

- There are **6 maps** (height maps of Mars) with **5 scenarios each**, so **30 scenarios**. In each scenario a rover
  lands at a fixed point and must reach a sample within **500 time steps**.
- The rover has **4 forms**. Each form is an 11×11 mask: the better the mask matches the terrain under the rover,
  the faster the rover moves.
- A **neural network** drives the rover. At each step it sees the terrain around it (89×89 pixels) and its own state,
  and decides **where to turn** and **when to change form**. After a change of form, the rover must keep that form
  for a few steps (cooldown).
- **Fitness** of one scenario: `T / T_min × (1 + d / d0)`, where `T` is the time the rover needed, `T_min` the time
  of a straight line at full speed, `d` the distance left to the sample at the end and `d0` the starting distance.
  The final score is the **average over the 30 scenarios**. A perfect rover would score 1; **lower is better**.

A solution is a single vector (chromosome) of **19133 numbers**:

| Part | Size | Allowed values |
| --- | --- | --- |
| 4 form masks (11×11 each) | 484 | -100 to 100 (centre of each mask: 1e-16 to 100) |
| Network biases | 146 | -100 to 100 |
| Network weights | 18496 | -100 to 100 |
| Network settings (2 pooling types, 5 activation types) | 7 | integers |

---

## 2. Results

| Run | Fitness | Notes |
| --- | --- | --- |
| **Seed 16, default configuration (Kaggle)** | **1.6691** | best of 24 seeds |
| `artifacts/chromosomes/chromosome_1.6783.npy` | 1.6783 | best of 3 earlier seeds, 28 of 30 samples reached |
| `artifacts/chromosomes/chromosome_2.0469.npy` | 2.0469 | rover that changes form at every possible step |
| `artifacts/chromosomes/chromosome_2.0211.npy` | 2.0211 | original solution of team ML Actonauts |

All fitness values are computed with the official evaluation code. For comparison, the best score on the public
leaderboard is 1.856 (December 2026).

### Experiments on Kaggle

The whole pipeline was run on [Kaggle](https://www.kaggle.com) with the default configuration
([`configs/default.yml`](configs/default.yml)) for **24 different seeds**. The seed changes every random choice of the
pipeline (clustering, mask fitting, network training), and the results differ quite a lot from one seed to another,
so trying many seeds and keeping the best one pays off. The best run was **seed 16 with a fitness of 1.6691**.

To run a given seed:

```bash
uv run morphing-rovers run -c configs/default.yml -s seed=16 -s output_dir=runs/seed16
```

---

## 3. How the solution works

The optimisation uses gradient descent (Adam), dynamic programming and imitation learning. It runs in 4 steps:

1. **Design the 4 forms (masks).** Terrain patches along the way from each landing site to its sample are collected,
   compressed with a convolutional autoencoder and PCA, and split into 4 groups with K-Means. For each group, a mask
   is optimised with Adam to be as fast as possible on that kind of terrain. The masks are then refined on the real
   routes of the rover, to minimise the total travel time.
2. **Choose the direction in each scenario.** Driving straight at the sample is not always the fastest. For each
   scenario, angles from -16° to +16° away from the sample are tried (grid search) and the fastest one is kept.
3. **Steering.** The steering is built directly into the network weights (no training needed): the network turns
   towards the sample with the chosen angle. The network recognises each scenario from its first view of the terrain
   and stores the right angle in its memory (the weights are computed with least squares).
4. **When to change form.** Dynamic programming finds, for each route, the best moments to change form. The network
   then learns to copy these decisions (imitation learning, DAgger), with more weight on the decisions that save the
   most time.

### Checked against the official challenge

- `src/morphing_rovers/udp.py` gives the same simulation and fitness as the official evaluation code (the changes
  are only code style and helpers, listed at the top of the file).
- The maps, `coordinates.txt` and `example_rover.npy` are byte-identical to the official files.
- All chromosomes in `artifacts/chromosomes` respect the size and value limits of the challenge.

---

## 4. Getting started

Requirements: Python 3.10 or above and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                   # install the dependencies
uv run morphing-rovers run -c configs/default.yml         # run the whole optimisation
uv run morphing-rovers evaluate artifacts/chromosomes/chromosome_1.6783.npy --plot   # score a chromosome
```

- Any setting of [`configs/default.yml`](configs/default.yml) can be changed from the command line with `-s`,
  e.g. `-s seed=16` or `-s output_dir=runs/test`.
- `evaluate` also accepts `--scenarios 0 5` to score only some scenarios.
- A run saves its results in `output_dir` (by default `runs/default`): the configuration used, the masks, the chosen
  angles, the training history and `best_chromosome.npy`.
- With [just](https://just.systems): `just solve` runs the optimisation and `just export` evaluates the best
  chromosome saved so far (also works on an interrupted run).

Tests:

```bash
uv run pytest                 # all tests, ~1.5 min
uv run pytest -m "not slow"   # skip the full 30-scenario evaluations
```

---

## 5. Project structure

| Path | Content |
| --- | --- |
| `configs/default.yml` | All the settings of the optimisation |
| `src/morphing_rovers/udp.py` | Simulation and fitness of the challenge |
| `src/morphing_rovers/masks.py`, `autoencoder.py` | Step 1: terrain patches, autoencoder, clustering, mask fitting |
| `src/morphing_rovers/routes.py` | Step 2 and 4: rover routes, angle search, best moments to change form |
| `src/morphing_rovers/chromosome.py` | Step 3: reading and writing chromosomes, steering built into the network |
| `src/morphing_rovers/experts.py`, `imitation.py` | Step 4: imitation learning of the network |
| `src/morphing_rovers/pipeline.py`, `config.py`, `cli.py` | Full pipeline, configuration and command line |
| `src/morphing_rovers/data/` | Official maps and coordinates |
| `artifacts/` | Pretrained autoencoder and saved chromosomes |
| `tests/` | Tests |

---

## 6. Figures (fitness 1.6783)

The 4 optimised rover forms:

![Rover forms](images/rovers_masks.png)

Rover trajectories in the 30 scenarios:

![Trajectories](images/trajectories.png)
