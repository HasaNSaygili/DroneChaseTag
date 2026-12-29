"""Figures and table numbers of the final paper, computed only from the files under experiments/.

Usage (repo root):  python scripts/paper_figures.py        # writes paper/fig_*.pdf, prints the numbers (~1 min, CPU)

  fig_method.pdf    what a drone senses, and how the parallel games are divided during self-play
  fig_match.pdf     two recorded games: searching among obstacles, and the vertical loop in the empty arena
  fig_matrix.pdf    every chaser version against every evader version (unseen arenas, mean of 3 seeds)
  fig_outcomes.pdf  how the last control match ended, one bar per training run
"""
import glob
import json
import os
import pickle

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

from chase_tag.arenas import make_arena_set, unpack_layout
from chase_tag.env import ChaseTagEnv
from chase_tag.geometry import N_RAYS_H, RAY_DIRS, rays
from chase_tag.play import make_runner, split_games
from chase_tag.ppo import actor_dist
from chase_tag.rules import C_CRASH, CHASER, E_CRASH, EVADER, MAX_STEPS, OUTCOME_NAMES, TAG, TIMEOUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from matplotlib.patheffects import withStroke

OUT = "paper"
GROUPS = {"obstacles": [f"sp-faz1-anchor2-floor-s{s}" for s in range(3)],
          "obstacles, no pool": [f"abl-nopool-faz1-s{s}" for s in range(3)],
          "empty arena": [f"sp-empty-anchor2-floor-s{s}" for s in range(3)]}
RED, ORANGE, SKY, BLUE = "#B8401B", "#E0874F", "#5E92EC", "#2457B3"     # chaser = warm, evader = blue
INK, SOFT, GRID = "#1b1b1b", "#5f6368", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": SOFT, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})


def read(run, name):
    with open(os.path.join("experiments", run, name), encoding="utf-8") as f:
        return json.load(f)


def metrics(run):
    """One row per PPO update. A generation that was interrupted and repeated appears twice: the last row counts."""
    rows = {}
    with open(os.path.join("experiments", run, "metrics.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["gen"], r["update"]] = r
    return [rows[k] for k in sorted(rows)]


def record(run, game):
    """Play the last chaser against the last evader in unseen arenas; return one game (same seeds as watch_selfplay)."""
    cfg = read(run, "config.json")
    nets = []
    for role in ("chaser", "evader"):
        with open(sorted(glob.glob(f"experiments/{run}/{role}_gen*.pkl"))[-1], "rb") as f:
            nets.append(jax.tree.map(jnp.asarray, pickle.load(f)))
    arenas = make_arena_set(200, phase=cfg["phase"], n_obst=tuple(cfg["n_obst"]), seed=cfg["seed"] + 999, verbose=False)
    env = ChaseTagEnv(2, arenas)

    def policy(s, mem, key):
        obs = env.observe(s)
        acts = []
        for me, p in ((CHASER, nets[0]), (EVADER, nets[1])):
            mu, std = actor_dist(p, obs[:, me], cfg["squash_mean"])
            acts.append(mu + std * jax.random.normal(jax.random.fold_in(key, me), mu.shape))
        return jnp.stack(acts, 1), mem

    run_games = make_runner(env, policy, lambda mem, done: mem)
    _, (_, _, _, rec) = run_games(env.reset(jax.random.PRNGKey(0)), None, jax.random.PRNGKey(1), MAX_STEPS * 4)
    a, b, outcome = split_games(rec)[game]
    pos, visible = np.asarray(rec["pos"])[a:b + 1], np.asarray(rec["visible"])[a:b + 1]
    print(f"{run} game {game}: outcome {outcome} after {(b - a + 1) / 50:.1f} s, "
          f"evader hidden {100 * np.mean(~visible):.0f}% of the time")
    i = int(np.asarray(rec["arena_idx"])[a])
    return pos, visible, unpack_layout(arenas, i), jax.tree.map(lambda x: x[i], env.arena_set)


def draw_obstacles(ax, layout):
    """Boxes and cylinders seen from above."""
    boxes, cyls = layout
    for lo, hi in boxes:
        ax.add_patch(Rectangle(lo[:2], *(hi - lo)[:2], color="#b9bcc0", lw=0, zorder=2))
    for cx, cy, r, *_ in cyls:
        ax.add_patch(Circle((cx, cy), r, color="#b9bcc0", lw=0, zorder=2))


def fig_method():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 1.6), gridspec_kw=dict(width_ratios=[1, 1.12]))

    pos, visible, layout, arena = record("sp-faz1-anchor2-floor-s0", 1)
    t = 95                                                                     # 1.9 s: the evader has not been seen yet
    assert not visible[:t + 1].any()
    me, opp, seen = pos[t, CHASER], pos[t, EVADER], pos[0, EVADER]             # last known place = its starting corner
    draw_obstacles(ax, layout)
    for d, r in zip(RAY_DIRS[:N_RAYS_H], np.asarray(rays(jnp.asarray(me), arena))):
        ax.plot(*zip(me[:2], me[:2] + d[:2] * r), color=ORANGE, lw=0.6)
        ax.plot(*(me[:2] + d[:2] * r), ".", color=ORANGE, ms=2.2, zorder=3)
    ax.plot(*me[:2], "o", color=RED, ms=4, zorder=4)
    ax.plot(*opp[:2], "o", color=BLUE, ms=4, zorder=4)
    ax.plot(*seen[:2], "o", mfc="white", mec=BLUE, mew=0.8, ms=4, zorder=4)
    halo = [withStroke(linewidth=1.8, foreground="white")]
    ax.text(me[0] - 0.3, me[1] - 0.1, "chaser", ha="right", va="center", color=INK, path_effects=halo, zorder=5)
    ax.text(opp[0] + 0.3, opp[1] + 0.35, "evader", ha="right", va="bottom", color=INK, path_effects=halo, zorder=5)
    ax.set(xlim=(0, 6), ylim=(0, 6), aspect="equal", xticks=[], yticks=[])
    ax.set_title("(a) what the chaser senses", fontsize=7.5, loc="left", pad=3)

    for k in range(8):                                                         # top to bottom, as in selfplay.py
        color = BLUE if k < 4 else "#a9c3ee" if k < 6 else "#b9bcc0"
        bx.add_patch(Rectangle((0, 7 - k + 0.06), 1.7, 0.88, color=color, lw=0))
    for y, text in ((6, "4 blocks: newest\nopponent"), (3, "2 blocks: pool of\npast opponents"), (1, "2 blocks: hand-written\nopponent (anchor)")):
        bx.text(2.0, y, text, va="center", color=INK, linespacing=1.05)
    bx.set(xlim=(0, 8.2), ylim=(0, 8))
    bx.axis("off")
    bx.set_title("(b) whom the learner plays", fontsize=7.5, loc="left", pad=3)
    fig.subplots_adjust(left=0.01, right=0.995, bottom=0.015, top=0.9, wspace=0.08)
    fig.savefig(os.path.join(OUT, "fig_method.pdf"))


def fig_match():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 1.95), gridspec_kw=dict(width_ratios=[1.12, 1]))

    pos, visible, layout, _ = record("sp-faz1-anchor2-floor-s0", 1)
    draw_obstacles(ax, layout)
    cuts = np.flatnonzero(np.diff(visible.astype(int))) + 1                    # solid = the two drones see each other
    for seg in np.split(np.arange(len(pos)), cuts):
        seg = np.append(seg, min(seg[-1] + 1, len(pos) - 1))
        for k, c in ((CHASER, RED), (EVADER, BLUE)):
            ax.plot(*pos[seg, k, :2].T, color=c, lw=1.1, ls="-" if visible[seg[0]] else (0, (2, 1.2)))
    for k, c, name, dx, dy in ((CHASER, RED, "chaser", 0.3, 0.0), (EVADER, BLUE, "evader", -0.25, -0.12)):
        ax.plot(*pos[0, k, :2], "o", color=c, ms=3.5)
        ax.text(pos[0, k, 0] + dx, pos[0, k, 1] + dy, name, color=INK, ha="left" if dx > 0 else "right", va="center")
    ax.plot(*pos[-1].mean(0)[:2], "x", color=INK, ms=5, mew=1.2)
    ax.text(pos[-1].mean(0)[0] - 0.22, pos[-1].mean(0)[1] + 0.02, "tag", color=INK, ha="right", va="center")
    ax.set(xlim=(0, 6), ylim=(0, 6), aspect="equal", xticks=[0, 3, 6], yticks=[0, 3, 6], xlabel="x (m)")
    ax.set_ylabel("y (m)", labelpad=1)
    ax.set_title("(a) obstacles, from above", fontsize=7.5, loc="left", pad=3)

    pos, *_ = record("sp-empty-anchor2-floor-s0", 4)
    s = slice(12 * 50, 18 * 50)                                                # six seconds of a 20 s game
    bx.plot(pos[s, CHASER, 1], pos[s, CHASER, 2], color=RED, lw=0.7)
    bx.plot(pos[s, EVADER, 1], pos[s, EVADER, 2], color=BLUE, lw=1.1)
    bx.set(xlim=(1.5, 4.5), ylim=(0, 2), xticks=[2, 3, 4], yticks=[0, 1, 2], xlabel="y (m)")
    bx.set_ylabel("height (m)", labelpad=1)
    bx.set_title("(b) empty, from the side", fontsize=7.5, loc="left", pad=3)
    bx.plot([], [], color=BLUE, lw=1.1, label="evader")
    bx.plot([], [], color=RED, lw=0.7, label="chaser")
    bx.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1, labelspacing=0.2)
    for a in (ax, bx):
        a.tick_params(pad=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig_match.pdf"))


def fig_matrix():
    cmap = LinearSegmentedColormap.from_list("who_wins", [BLUE, "#a9c3ee", "#efefef", "#eab79c", RED])
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, name in zip(axes, ("obstacles", "empty arena")):
        W = np.mean([100 * np.array(read(r, "elo/elo.json")["chaser_score"]) for r in GROUPS[name]], 0)
        im = ax.imshow(W, cmap=cmap, vmin=0, vmax=100, origin="lower")
        for i, j in ((0, 0), (0, 10), (10, 0), (10, 10)):
            ax.text(j - 0.4 if j == 0 else j + 0.4, i, f"{W[i, j]:.0f}", ha="left" if j == 0 else "right",
                    va="center", fontsize=7,
                    color="white" if abs(W[i, j] - 50) > 33 else INK)
        ax.set(xticks=[0, 5, 10], yticks=[0, 5, 10], xlabel="evader version")
        ax.set_title(name, fontsize=7.5, loc="left", pad=3)
        ax.tick_params(pad=1.5)
    axes[0].set_ylabel("chaser version", labelpad=1)
    fig.subplots_adjust(left=0.085, right=0.87, bottom=0.17, top=0.9, wspace=0.1)
    cax = fig.add_axes([0.89, 0.2, 0.022, 0.67])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 50, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
    cb.set_label("chaser wins (%)", labelpad=-2)
    fig.savefig(os.path.join(OUT, "fig_matrix.pdf"))


def fig_outcomes():
    parts = ((TAG, "tag", RED), (E_CRASH, "evader crashed", ORANGE),
             (C_CRASH, "chaser crashed", SKY), (TIMEOUT, "survived 20 s", BLUE))
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    y, ticks = 0.0, []
    for name, runs in GROUPS.items():
        for s, run in enumerate(runs):
            last = [r for r in metrics(run) if r["eval_pct"]][-1]["eval_pct"]   # 4096 games, last chaser vs last evader
            left = 0.0
            for k, label, color in parts:
                v = last[OUTCOME_NAMES[k]]
                ax.barh(y, v, left=left, height=0.74, color=color, edgecolor="white", linewidth=0.8)
                left += v
            win = last[OUTCOME_NAMES[TAG]] + last[OUTCOME_NAMES[E_CRASH]]
            ax.text(101.5, y, f"{win:.0f}", va="center", color=INK)
            ticks.append((y, f"seed {s}"))
            y -= 1
        ax.text(-17, y + 2, name.replace(", ", ",\n"), va="center", ha="right", color=INK)
        y -= 0.55
    ax.text(1.015, 1.0, "chaser\nwins", transform=ax.transAxes, va="bottom", color=SOFT, fontsize=6.5, linespacing=0.95)
    ax.set_yticks(*zip(*ticks))
    ax.tick_params(axis="y", length=0, pad=2, labelcolor=SOFT, labelsize=6.8)
    ax.set(xlim=(0, 100), ylim=(y + 0.9, 0.5), xticks=[0, 25, 50, 75, 100], xlabel="share of games (%)")
    ax.axvline(50, color=INK, lw=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    fig.legend(handles, [p[1] for p in parts], ncol=4, frameon=False, loc="upper center", handlelength=0.8,
               handleheight=0.8, columnspacing=1.0, handletextpad=0.4, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.29, right=0.905, bottom=0.165, top=0.86)
    fig.savefig(os.path.join(OUT, "fig_outcomes.pdf"))


def numbers():
    """Every number of the results table, per seed and as mean and standard deviation over the 3 seeds."""
    for name, runs in GROUPS.items():
        table = {}
        for run in runs:
            e, rows = read(run, "elo/elo.json"), metrics(run)
            W = 100 * np.array(e["chaser_score"])                              # W[i, j]: chaser i beats evader j

            def anchor(gen, k):                                                # games against the scripted opponent
                c = sum(np.array(r["block_counts"])[-2:].sum(0) for r in rows if r["gen"] == gen)
                return 100 * c[k] / c[1:].sum()

            last = [r for r in rows if r["eval_pct"]][-1]["eval_pct"]
            for key, v in {
                "final chaser beats final evader (4096 games, training arenas)": last[OUTCOME_NAMES[TAG]] + last[OUTCOME_NAMES[E_CRASH]],
                "final chaser beats final evader (unseen arenas)": W[10, 10],
                "base chaser beats final evader (unseen arenas)": W[0, 10],
                "final evader beats final chaser (unseen arenas)": 100 - W[10, 10],
                "base evader beats final chaser (unseen arenas)": 100 - W[10, 0],
                "base chaser beats base evader (unseen arenas)": W[0, 0],
                "final chaser beats older evaders": W[10, :10].mean(),
                "final evader beats older chasers": 100 - W[:10, 10].mean(),
                "Elo gain chaser": e["elo_chaser"][-1] - e["elo_chaser"][0],
                "Elo gain evader": e["elo_evader"][-1] - e["elo_evader"][0],
                "scripted evader tagged by last chaser (training games)": anchor(18, TAG),
                "scripted chaser tags last evader (training games)": anchor(19, TAG),
                "training steps (M)": rows[-1]["total_steps"] / 1e6,
                "training games (M)": sum(sum(r["outcome_counts"][1:]) for r in rows) / 1e6,
            }.items():
                table.setdefault(key, []).append(v)
        print(f"\n== {name}")
        for key, v in table.items():
            print(f"  {key:62s} {' / '.join(f'{x:.1f}' for x in v):24s} mean {np.mean(v):.1f}  sd {np.std(v, ddof=1):.1f}")


if __name__ == "__main__":
    numbers()
    fig_matrix()
    fig_outcomes()
    fig_method()
    fig_match()
