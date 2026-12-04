# ESA Morphing Rovers optimisation challenge (SpOC 2)

Solution to the **Morphing Rovers** problem of ESA's Space Optimisation Competition 2
([challenge page](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/About),
[problem page and leaderboard](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/p/morphing-rovers),
[official repository](https://github.com/esa/SpOC2)), organised by ESA's Advanced Concepts Team for GECCO 2023.

This project builds on the solution of team ML Actonauts, which finished 2nd overall in the competition with a
submitted fitness of 2.0211.

## Results

**Best fitness: 1.6691** (seed 16), averaged over the 30 scenarios (lower is better).

| Chromosome | Fitness | Notes |
| --- | --- | --- |
| seed 16, default config (Kaggle) | **1.6691** | best of the 24 seeds run on Kaggle |
| `artifacts/chromosomes/chromosome_1.6783.npy` | 1.6783 | best of 3 earlier seeds of the default config (1.6783, 1.6818, 1.6886), 28/30 samples reached |
| `artifacts/chromosomes/chromosome_2.0211.npy` | 2.0211 | solution submitted during the competition |
| `artifacts/chromosomes/chromosome_2.0469.npy` | 2.0469 | always-switching variant |

For reference, the best score on the public leaderboard is 1.856 (checked in December 2026). Fitness values above
are computed locally with the official evaluation code; a value only appears on the leaderboard once the chromosome
is submitted on the platform.

### Runs on Kaggle

The full optimisation was run on [Kaggle](https://www.kaggle.com) with the default configuration
([`configs/default.yml`](configs/default.yml)) for **24 different seeds**, each seed changing the random
initialisation of the whole pipeline (clustering, mask fitting and network training). Results vary noticeably from
seed to seed, so running several seeds and keeping the best one is part of the method. The best run was
**seed 16, with a fitness of 1.6691**. A single seed is reproduced with:

```bash
uv run morphing-rovers run -c configs/default.yml -s seed=16 -s output_dir=runs/seed16
```

## The challenge

30 samples are spread over 6 Mars-like height maps (5 per map). For each sample, a rover lands at a fixed site and
has 500 time steps to reach it. The rover can morph between 4 forms; its speed at each step depends on how well the
active form matches the 11×11 patch of terrain under it. A neural network, which sees an 89×89 view of the terrain
around the rover, its state and its own previous hidden activity, decides at each step how to turn (at most π/4) and
when to morph. A morph always picks the best form for the current terrain and locks it for a cooldown.

The fitness of a scenario is `T / T_min · (1 + d / d_0)`, where `T` is the time taken, `T_min` the time of a straight
line at maximum speed, `d` the final distance to the sample (0 once within 6 pixels) and `d_0` the initial distance.
Leaving the map or running out of time gives the maximum time. The score is the mean over the 30 scenarios.

A solution is one decision vector (chromosome) of **19133 values**:

| Part | Size | Bounds |
| --- | --- | --- |
| 4 form masks, 11×11 each | 484 | [-100, 100], the centre of each mask in [1e-16, 100] |
| Network biases | 146 | [-100, 100] |
| Network weights | 18496 | [-100, 100] |
| Pooling types p1, p2 and activation types a1–a5 | 7 | integers: p in {0, 1}, a1–a4 in 0–6, a5 in 0–4 |

### Compliance with the challenge requirements

- `src/morphing_rovers/udp.py` runs the same simulation and fitness as the official evaluation code: the differences
  are code style, loading the data from the package, evaluating a subset of the scenarios, and a hook to record the
  rover state (listed at the top of the file). The rover orientation is accumulated in double precision as with the
  NumPy 1.x versions the official code was written for.
- The maps, `coordinates.txt` and `example_rover.npy` in `src/morphing_rovers/data` are byte-identical to the
  official files of the challenge.
- `morphing-rovers submit` checks the length, bounds and integer values of a chromosome before writing it in the
  format of the official submission helper (`challenge: spoc-2-morphing-rovers`, `problem: morphing-rovers`).
- All the chromosomes of `artifacts/chromosomes` are within the bounds of the challenge.

## Method

The optimisation is gradient based (Adam) and relies on dynamic programming and imitation learning rather than on a
metaheuristic. It runs in 4 stages, all configured by one file ([`configs/default.yml`](configs/default.yml)):

1. **Masks of the 4 rover forms.** The terrain patches a rover drives over when heading straight for its sample are
   encoded by a convolutional autoencoder (a pretrained one is in `artifacts/autoencoder.pt`), reduced with PCA and
   clustered with K-Means (Gaussian mixture and agglomerative clustering are available too). One mask is fitted per
   cluster by gradient ascent (Adam) on the velocity function, then the masks are refined by reassigning each patch
   to its fastest mask and refitting them. They are then refined on the routes of the rover, by alternating the
   fastest switching schedule and an Adam descent on the time spent in each mode (the mean of 1 / velocity, each
   scenario counting the same). Set `masks.from_chromosome` to reuse the masks of an existing chromosome instead.
2. **Heading offsets.** Heading straight for the sample is not the fastest way there: a rover keeping a constant
   angle from the sample spirals into it, over a different terrain. The best angle of each scenario (-16° to 16°) is
   found by grid search on the fastest switching schedule of each candidate, alternating with the refinement of the
   masks (`offsets` section). Candidates leaving the map are scored like the simulator scores them, which rules them
   out.
3. **Steering.** Heading for the sample is a linear function of an input of the network, so by default it is wired
   into the network, on a hidden channel kept apart from training (`steering: wired`). The offsets are wired too:
   the first view tells the scenario apart, and a code solved in closed form from it (least squares with a
   pseudo-inverse) is latched in the recurrent channel. With `steering: learned`, the network imitates experts
   instead: the rover drives with its current network while an expert gives the steering it should have taken,
   heading for the sample or following an arc for the scenarios listed in `imitation.radius_factors`, on an
   increasing number of simulation steps per scenario. Arcs need learned steering, as following them is not a
   function a wired network can compute.
4. **Switching.** A rover can only morph into the best form for the terrain under it, and doing so locks that form
   for 9 steps, which may not be worth it depending on the terrain ahead. Dynamic programming over each route gives
   the fastest schedule, and the switch output of the network imitates it, DAgger-style: it is fitted (Adam,
   cost-sensitive logistic loss) to the decisions met in its own rollouts, each weighted by the steps at stake.

The run writes `config.yml`, `heading_offsets.json`, `masks.npy`, `switching.csv` (and `history.csv` with
`steering: learned`), `best_chromosome.npy` and `submission.json` to `output_dir`.

## Set-up

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.10 or above):

```bash
uv sync
```

## Usage

```bash
uv run morphing-rovers run -c configs/default.yml
# any value can be overridden from the command line
uv run morphing-rovers run -c configs/default.yml -s seed=16 -s output_dir=runs/seed16
```

With [just](https://just.systems), `just solve` runs the same optimisation and copies the result to `solution.json`
at the root of the repository (extra arguments go to the command line, e.g. `just solve -s seed=16`).
`just export` writes `solution.json` from the best chromosome saved so far, which also works on an interrupted run.

Other commands:

```bash
uv run morphing-rovers evaluate artifacts/chromosomes/chromosome_1.6783.npy [--scenarios 0 5] [--plot]
uv run morphing-rovers submit runs/seed16/best_chromosome.npy -o submission.json --name my-submission
# fitness of single scenarios on each arc of the config's `sweep` section, driven by the fastest switching
# schedule, to choose `imitation.radius_factors`
uv run morphing-rovers sweep -c configs/default.yml -s sweep.scenarios=null
```

The submission file is then uploaded on [optimize.esa.int/submit](https://optimize.esa.int/submit).

## Code layout

| Module | Content |
| --- | --- |
| `udp.py` | Challenge simulation and fitness, identical in behaviour to the official evaluation code |
| `chromosome.py` | Split, assemble, save and load chromosomes, wired steering and heading offsets |
| `masks.py`, `autoencoder.py` | Mode views along the straight paths, autoencoder, clustering, mask fitting |
| `routes.py` | Routes driven by the rover, fast simulation along them, fastest switching schedule and offset search |
| `experts.py`, `imitation.py` | Expert steering (straight line, arc, heading offset) and imitation learning of both network outputs |
| `pipeline.py`, `config.py`, `cli.py` | End-to-end optimisation, its configuration and the command line |
| `submission.py` | Submission file for the ESA optimise platform |

## Tests

```bash
uv run pytest                 # ~1.5 min
uv run pytest -m "not slow"   # skips the full 30-scenario evaluations
```

## Rovers' optimized masks (seed 16, fitness 1.6694):

![ESA Morphing Rovers](images/rovers_masks.png)

## Trajectories for the 30 scenarios (seed 16, fitness 1.6694):

![ESA Morphing Rovers](images/trajectories.png)

## Fitness comparison across seeds

Each point shows a chromosome's average fitness across the 30 scenarios. Lower is better. Among the 19 downloaded chromosomes evaluated, seed 16 achieved the best fitness: **1.6694**.

![Final fitness by seed](images/fitness_by_seed.png)
