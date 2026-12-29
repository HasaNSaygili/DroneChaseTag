# Drone Chase Tag

Two simulated nano drones play one-against-one chase tag with the [World Chase Tag](https://www.worldchasetag.com/the-rulebook)
rules in a 6 × 6 × 2 m arena with random obstacles, and both learn the game from scratch by self-play
reinforcement learning (PPO). Deep Learning course project; the paper is `paper/final.tex`.

- Simulator: [Crazyflow](https://arxiv.org/abs/2606.01478) 0.4.0 (JAX), Crazyflie 2.1 Brushless model.
- Everything (simulation, PPO, self-play) is compiled with `jax.jit` and runs 16 384 games at once on one GPU.
- Results are simulation only, with perfect position sensing.

## Install

Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest tests          # small CPU tests: geometry, rules, arenas, PPO and self-play parts
```

Training needs a GPU. All runs were trained on Google Colab (A100 or L4).

## Reproduce the results

Every run has its own notebook under `notebooks/runs/`, pinned to the code version it was run with.
Open it in Colab (links in `notebooks/README.md`), choose a GPU runtime and run the cells in order.
Settings and results of every run are listed in `experiments/LOG.md`.

| Paper | Runs | Notebook |
|---|---|---|
| Baselines (base agents) | `ppo-*-empty-fix-s0`, `ppo-chaser-faz1-long*`, `ppo-evader-faz1-long-s*` | `sweep-base-empty`, `sweep-base-faz1` |
| Self-play, obstacles, seed 0 | `sp-faz1-anchor2-floor-s0` | `sp-faz1-anchor2-floor-s0`, `eval-…`, `watch-…` |
| Self-play, empty arena, seed 0 | `sp-empty-anchor2-floor-s0` | `sp-empty-anchor2-floor-s0`, `eval-…`, `watch-…` |
| Seeds 1–2 and the no-pool ablation | `sp-*-anchor2-floor-s1/-s2`, `abl-nopool-faz1-s0/1/2` | `sweep-seeds-nopool` |
| Table II (failures) | one run per row, named in `experiments/LOG.md` | `notebooks/runs/<run>.ipynb` |

The small outputs of each run (config, logs, metrics, Elo tournament, final networks) are in `experiments/<run>/`.
Figures 1–4 and the numbers of Table III are computed from these files only, on a CPU in about a minute:

```bash
python scripts/paper_figures.py     # writes paper/fig_*.pdf and prints the table numbers
```

A local smoke test of self-play on a CPU: `python scripts/selfplay.py --name test --small`.

## Code

`src/chase_tag/`, in order of dependency:

| File | What it does |
|---|---|
| `rules.py` | all rule constants and the reward table |
| `arenas.py` | random arena layouts and the connectivity check (NumPy, generated before training) |
| `geometry.py` | rays, line of sight, collisions |
| `env.py` | Crazyflow physics plus the game rules: observation, step, reward, reset |
| `scripted.py` | hand-written opponents: shortest-path chaser, OPEN's potential-field evader |
| `ppo.py` | networks, advantage estimation, PPO loss, training one role against a fixed opponent |
| `selfplay.py` | generations, opponent pool (PFSP), anchor blocks, control games |
| `eval.py` | round-robin tournament and Bradley–Terry (Elo) ratings |
| `play.py`, `viewer.py` | common policy interface for recorded games, 3D replay in MuJoCo |

`scripts/` holds thin command-line wrappers, `notebooks/` the Colab templates (`train`, `sweep`, `eval`, `watch`).
`docs/anlatim/index.html` is an interactive walkthrough of the project in Turkish (open it in a browser).
