"""Data of the walkthrough page (index.html in this folder): recorded games and results, written to data.js.

Usage (repo root):  python docs/anlatim/build_data.py        # ~1 min, CPU

Nothing is typed in by hand: results are read from experiments/, games are replayed with the last networks of
two runs in arenas that were never used for training (same seeds as scripts/watch_selfplay.py).
"""
import glob
import json
import os
import pickle
import subprocess
import textwrap

import jax
import jax.numpy as jnp
import numpy as np

from chase_tag.arenas import make_arena_set, unpack_layout
from chase_tag.env import ChaseTagEnv, clip_speed
from chase_tag.ppo import actor_dist, critic_value
from chase_tag.rules import MAX_STEPS, OUTCOME_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
EVERY = 2                                                     # keep every 2nd step: 25 frames per second
GROUPS = {"obst": "sp-faz1-anchor2-floor-s{}", "nopool": "abl-nopool-faz1-s{}", "empty": "sp-empty-anchor2-floor-s{}"}


COMMIT = "bd9374c"                                            # the code excerpts and GitHub links show this version
CODE = dict(reward=("rules", 32, 39), connected=("arenas", 101, 105), sight=("geometry", 113, 117), observe=("env", 170, 179),
            command=("env", 202, 210), outcome=("env", 214, 220), actor=("ppo", 127, 128), gae=("ppo", 227, 233),
            loss=("ppo", 240, 249), opponent=("selfplay", 149, 159), pfsp=("selfplay", 301, 304), control=("selfplay", 320, 327))


def excerpt(module, a, b):
    path = f"src/chase_tag/{module}.py"
    text = subprocess.run(["git", "show", f"{COMMIT}:{path}"], capture_output=True, check=True).stdout.decode("utf-8")
    return dict(path=path, a=a, b=b, text=textwrap.dedent("\n".join(text.splitlines()[a - 1:b])))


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


def ints(x, scale):
    return np.round(np.asarray(x) * scale).astype(int).ravel().tolist()


def layout(arena_set, i):
    """Boxes as [x0, y0, x1, y1] and cylinders as [x, y, radius], in metres (all obstacles reach from floor to ceiling)."""
    boxes, cyls = unpack_layout(arena_set, i)
    return dict(boxes=[[round(float(v), 2) for v in (*b[0, :2], *b[1, :2])] for b in boxes],
                cyls=[[round(float(v), 2) for v in c[:3]] for c in cyls])


def unseen_arenas(cfg):
    return make_arena_set(200, phase=cfg["phase"], n_obst=tuple(cfg["n_obst"]), seed=cfg["seed"] + 999, verbose=False)


def record(run, games):
    """Last chaser against last evader. Keeps what the networks saw (obs), asked for (cmd) and expected (value)."""
    cfg = read(run, "config.json")
    nets = []
    for role in ("chaser", "evader"):
        with open(sorted(glob.glob(f"experiments/{run}/{role}_gen*.pkl"))[-1], "rb") as f:
            nets.append(jax.tree.map(jnp.asarray, pickle.load(f)))
    arenas = unseen_arenas(cfg)
    env = ChaseTagEnv(2, arenas, opp_crash_reward=cfg["opp_crash_reward"])

    def body(s, key):
        k_act, k_env = jax.random.split(key)
        obs, cobs, acts = env.observe(s), env.critic_obs(s), []
        for me, p in enumerate(nets):
            mu, std = actor_dist(p, obs[:, me], cfg["squash_mean"])
            acts.append(mu + std * jax.random.normal(jax.random.fold_in(k_act, me), mu.shape))
        a = jnp.stack(acts, 1)
        value = jnp.stack([critic_value(p, cobs[0, me]) for me, p in enumerate(nets)])
        s_next, _, _, info = env.step(s, a, k_env)
        return s_next, dict(pos=s.data.states.pos[0], obs=obs[0], cmd=clip_speed(a)[0], value=value, t=s.t[0],
                            visible=s.visible[0, 0], arena=s.arena_idx[0], outcome=info["outcome"][0])

    _, rec = jax.jit(lambda s, k: jax.lax.scan(body, s, jax.random.split(k, MAX_STEPS * 4)))(
        env.reset(jax.random.PRNGKey(0)), jax.random.PRNGKey(1))
    rec = {k: np.asarray(v) for k, v in rec.items()}
    starts = np.flatnonzero(rec["t"] == 0)
    out = []
    for g in games:
        a = starts[g]
        b = a + np.flatnonzero(rec["outcome"][a:] > 0)[0]                  # last step of this game
        keep = np.unique(np.append(np.arange(a, b + 1, EVERY), b))
        out.append(dict(run=run, game=g, seconds=round((b - a + 1) / 50, 1), outcome=OUTCOME_NAMES[rec["outcome"][b]],
                        hidden=round(100 * float(np.mean(~rec["visible"][a:b + 1]))), layout=layout(arenas, rec["arena"][a]),
                        step=(keep - a).tolist(), pos=ints(rec["pos"][keep], 1000), obs=ints(rec["obs"][keep], 100),
                        cmd=ints(rec["cmd"][keep], 100), value=ints(rec["value"][keep], 100),
                        visible="".join("1" if v else "0" for v in rec["visible"][keep])))
        print(f"{run} game {g}: {out[-1]['outcome']} after {out[-1]['seconds']} s, {len(keep)} frames")
    return out


def results(run):
    rows, elo = metrics(run), read(run, "elo/elo.json")
    gens = []
    for g in range(20):
        last = [r for r in rows if r["gen"] == g and r["eval_pct"]][-1]    # control games at the end of the generation
        gens.append(dict(role=last["learner"], steps=round(last["gen_steps"] / 1e6), win=round(100 * last["win_latest_eval"], 1),
                         ends={k: round(v, 1) for k, v in last["eval_pct"].items()}))
    return dict(run=run, gens=gens, win=ints(elo["chaser_score"], 1000),
                elo=dict(chaser=ints(elo["elo_chaser"], 1), evader=ints(elo["elo_evader"], 1)),
                steps=round(rows[-1]["total_steps"] / 1e6), games=round(sum(sum(r["outcome_counts"][1:]) for r in rows) / 1e6, 1))


def forgetting(run):
    """Share of games each version still wins against the hand-written opponents (scripts/vs_scripted.py)."""
    v = read(run, "vs_scripted.json")["versions"]
    return dict(run=run, chaser=[round(x["outcomes_pct"]["ebeleme"], 1) for x in v["chaser"]],
                evader=[round(x["outcomes_pct"]["süre doldu"], 1) for x in v["evader"]])


def own_crashes(run, gen):
    """Share of finished training games the learning chaser lost by crashing: [million steps, %], 5 updates together."""
    rows = [r for r in metrics(run) if r["gen"] == gen]
    c = np.array([r["outcome_counts"] for r in rows])
    return [[round(rows[i]["gen_steps"] / 1e6, 1), round(float(100 * c[i - 4:i + 1, 4].sum() / c[i - 4:i + 1, 1:].sum()), 1)]
            for i in range(9, len(rows), 2)]


data = dict(
    games=record("sp-faz1-anchor2-floor-s0", [1, 7]) + record("sp-empty-anchor2-floor-s0", [4]),
    arenas=[layout(unseen_arenas(read("sp-faz1-anchor2-floor-s0", "config.json")), i) for i in range(12)],
    runs={g: [results(name.format(s)) for s in range(3)] for g, name in GROUPS.items()},
    forget=dict(without=forgetting("sp-empty-lr1e4-s0"), anchor=forgetting("sp-empty-anchor2-floor-s0")),
    commit=COMMIT, code={k: excerpt(*v) for k, v in CODE.items()},
    lines={os.path.basename(f): sum(1 for _ in open(f, encoding="utf-8")) for f in glob.glob("src/chase_tag/*.py")},
    collapse=dict(before=own_crashes("sp-faz1-fix2-s0", 8), after=own_crashes("sp-faz1-lr1e4-s0", 8)),
)
path = os.path.join(HERE, "data.js")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write("// Written by build_data.py from experiments/. Do not edit.\nconst DATA = ")
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    f.write(";\n")
print(f"{path}: {os.path.getsize(path) / 1024:.0f} kB")
