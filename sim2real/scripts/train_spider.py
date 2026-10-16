"""Train the spider's leg brain (one small brain, copied onto all 8 legs) with PPO.

    python -m scripts.train_spider --hours 9            # overnight
    python -m scripts.train_spider --hours 9 --resume   # continue after a restart

Runs 3 worker processes with 8 simulated spiders each. The world gets harder on
its own (tasks/spider_walk.py): when the brain follows its commands well, bumps,
slopes, shoves and speeds grow; if it starts falling, they shrink again. The
"difficulty" number in the log (0..1.5) is how far it has got.

Saves runs/spider8/brain.pt (every 50 iterations) and appends to
runs/spider8/log.txt.
"""

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tasks.spider_walk import N_LEGS, OBS_CRITIC, OBS_LEG, SpiderEnv

RUN = Path("runs/spider8")
EPISODE_STEPS = 1000          # 20 s


# ---------------- simulation workers ----------------
def worker(conn, seed, n_envs):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + 12345)
    envs = [SpiderEnv(seed * 100 + i) for i in range(n_envs)]
    difficulty = 0.0
    steps = np.zeros(n_envs, int)

    def start(e):
        e.difficulty = difficulty * rng.uniform(0.5, 1.0)
        return e.reset()

    obs = [start(e) for e in envs]
    while True:
        msg, payload = conn.recv()
        if msg == "difficulty":
            difficulty = payload
            continue
        if msg == "obs":
            conn.send(obs)
            continue
        if msg == "close":
            break
        actions = payload                                  # (n_envs, 8, 3)
        out = []
        for i, e in enumerate(envs):
            o, r, fell, info = e.step(actions[i])
            steps[i] += 1
            truncated = (not fell) and steps[i] >= EPISODE_STEPS
            final_critic = o[1] if truncated else None
            if fell or truncated:
                info["episode_end"] = True
                info["episode_fell"] = fell
                steps[i] = 0
                o = start(e)
            obs[i] = o
            out.append((o, r, fell, truncated, final_critic, info))
        conn.send(out)


class Vec:
    def __init__(self, n_workers, per_worker, seed):
        ctx = mp.get_context("spawn" if os.name == "nt" else "fork")   # Windows can't fork
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, seed + w, per_worker), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.per = per_worker
        self.n = n_workers * per_worker

    def set_difficulty(self, d):
        for c in self.conns:
            c.send(("difficulty", d))

    def obs(self):
        for c in self.conns:
            c.send(("obs", None))
        res = [o for c in self.conns for o in c.recv()]
        return np.stack([r[0] for r in res]), np.stack([r[1] for r in res])

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.per:(w + 1) * self.per]))
        return [r for c in self.conns for r in c.recv()]


# ---------------- networks ----------------
class Normalizer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -5, 5)


class LegBrain(nn.Module):
    """The one brain every leg runs: its leg's 35 numbers in, 3 servo corrections out."""

    def __init__(self, hidden=64):
        super().__init__()
        self.norm = Normalizer(OBS_LEG)
        self.net = nn.Sequential(nn.Linear(OBS_LEG, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                                 nn.Linear(hidden, 3))
        nn.init.uniform_(self.net[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((3,), -2.3))

    def forward(self, leg_obs):                     # (..., 8, 35) -> mean (..., 8, 3)
        return self.net(self.norm(leg_obs))


class Critic(nn.Module):
    """Judges the whole robot's situation (training only, never on the robot)."""

    def __init__(self, hidden=256):
        super().__init__()
        self.norm = Normalizer(OBS_CRITIC)
        self.net = nn.Sequential(nn.Linear(OBS_CRITIC, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)


def log_prob(actor, leg_obs, act):
    mean = actor(leg_obs)
    std = actor.log_std.exp()
    lp = -0.5 * ((act - mean) / std) ** 2 - actor.log_std - 0.5 * np.log(2 * np.pi)
    return lp.sum(dim=(-1, -2)), mean


# ---------------- training ----------------
def keep_awake():
    """On Windows, ask the computer not to sleep while training runs (undone when it stops)."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    global RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=9.0, help="run this long (this run)")
    ap.add_argument("--total-hours", type=float, default=None,
                    help="stop when the brain has trained this long in all (counts earlier runs; for restart loops)")
    ap.add_argument("--workers", type=int, default=3, help="simulator processes (0 = CPU cores - 1)")
    ap.add_argument("--run", default=str(RUN), help="folder for brain.pt and log.txt")
    ap.add_argument("--benchmark", type=float, default=0,
                    help="just measure this computer's speed for this many seconds (nothing saved)")
    ap.add_argument("--envs", type=int, default=8, help="spiders per worker")
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.benchmark:
        import tempfile
        RUN = Path(tempfile.mkdtemp())
        args.hours, args.resume = args.benchmark / 3600, False
    else:
        RUN = Path(args.run)
    if args.workers <= 0:
        args.workers = max(1, (os.cpu_count() or 2) - 1)
    keep_awake()
    RUN.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    actor, critic = LegBrain(), Critic()
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    it, total_steps, difficulty, elapsed0 = 0, 0, 0.0, 0.0
    ck = RUN / "brain.pt"
    if args.resume and ck.exists():
        s = torch.load(ck, weights_only=False)
        actor.load_state_dict(s["actor"]); critic.load_state_dict(s["critic"]); opt.load_state_dict(s["opt"])
        it, total_steps, difficulty, elapsed0 = s["iteration"], s["steps"], s["difficulty"], s.get("elapsed", 0.0)
        print(f"Resumed at iteration {it}, {total_steps:,} steps, difficulty {difficulty:.2f}", flush=True)

    vec = Vec(args.workers, args.envs, args.seed * 10 + it)
    vec.set_difficulty(difficulty)
    leg_obs, crit_obs = vec.obs()
    N, T = vec.n, args.horizon
    gamma, lam, clip = 0.99, 0.95, 0.2
    start = time.time()
    log = open(RUN / "log.txt", "a")
    hist = {"r": [], "ev": [], "ew": [], "tilt": [], "ends": 0, "falls": 0}

    def save():
        tmp = RUN / "brain.pt.tmp"
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                    "iteration": it, "steps": total_steps, "difficulty": difficulty,
                    "elapsed": elapsed0 + time.time() - start}, tmp)
        os.replace(tmp, ck)

    def time_left():
        if args.total_hours is not None and elapsed0 + time.time() - start >= args.total_hours * 3600:
            return False
        return time.time() - start < args.hours * 3600

    print(f"Training with {args.workers} simulator processes x {args.envs} spiders", flush=True)
    while time_left():
        B_leg = np.zeros((T, N, N_LEGS, OBS_LEG), np.float32)
        B_crit = np.zeros((T, N, OBS_CRITIC), np.float32)
        B_act = np.zeros((T, N, N_LEGS, 3), np.float32)
        B_lp = np.zeros((T, N), np.float32)
        B_rew = np.zeros((T, N), np.float32)
        B_done = np.zeros((T, N), np.float32)
        B_val = np.zeros((T + 1, N), np.float32)
        with torch.no_grad():
            for t in range(T):
                lo, co = torch.from_numpy(leg_obs), torch.from_numpy(crit_obs)
                actor.norm.update(lo); critic.norm.update(co)
                mean = actor(lo)
                act = mean + actor.log_std.exp() * torch.randn_like(mean)
                lp, _ = log_prob(actor, lo, act)
                B_leg[t], B_crit[t], B_act[t], B_lp[t] = leg_obs, crit_obs, act.numpy(), lp.numpy()
                B_val[t] = critic(co).numpy()
                res = vec.step(act.numpy())
                for i, (o, r, fell, trunc, final, info) in enumerate(res):
                    if trunc:
                        r = r + gamma * float(critic(torch.from_numpy(final)[None])[0])
                    B_rew[t, i], B_done[t, i] = r, float(fell or trunc)
                    hist["r"].append(r); hist["ev"].append(info["err_v"]); hist["ew"].append(info["err_w"])
                    hist["tilt"].append(info["tilt"])
                    if info.get("episode_end"):
                        hist["ends"] += 1; hist["falls"] += int(info["episode_fell"])
                leg_obs = np.stack([r[0][0] for r in res]); crit_obs = np.stack([r[0][1] for r in res])
            B_val[T] = critic(torch.from_numpy(crit_obs)).numpy()
        # advantages (GAE)
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * B_val[t + 1] * nonterm - B_val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + B_val[:T]
        # PPO update
        f = lambda x: torch.from_numpy(x.reshape(T * N, *x.shape[2:]))  # noqa: E731
        L, C, A, LP, ADV, RET = f(B_leg), f(B_crit), f(B_act), f(B_lp), f(adv), f(ret)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        idx = np.arange(T * N)
        for _ in range(5):
            np.random.shuffle(idx)
            for mb in np.array_split(idx, 4):
                mb = torch.from_numpy(mb)
                lp, _ = log_prob(actor, L[mb], A[mb])
                ratio = torch.exp(lp - LP[mb])
                pol = -torch.min(ratio * ADV[mb], torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[mb]).mean()
                vloss = ((critic(C[mb]) - RET[mb]) ** 2).mean()
                loss = pol + 0.5 * vloss
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                with torch.no_grad():
                    actor.log_std.clamp_(-3.5, -1.0)
        it += 1
        total_steps += T * N
        # curriculum: harder when it tracks commands well and stays up
        if it % 5 == 0:
            ev = float(np.mean(hist["ev"][-T * N * 5:]))
            fall_rate = hist["falls"] / max(1, hist["ends"])
            if hist["ends"] == 0 or (fall_rate < 0.05 and ev < 0.035):
                difficulty = min(1.5, difficulty + 0.01)   # past 1.0: extra-hard worlds
            elif fall_rate > 0.2 or ev > 0.05:
                difficulty = max(0.0, difficulty - 0.01)
            vec.set_difficulty(difficulty)
        if it % 10 == 0:
            el = elapsed0 + time.time() - start
            msg = (f"it {it:6d} | {total_steps:>11,} steps | {total_steps / max(1, el):5.0f}/s | difficulty {difficulty:.2f} | "
                   f"reward/step {np.mean(hist['r']):.3f} | speed err {np.mean(hist['ev']) * 100:.1f} cm/s | "
                   f"turn err {np.mean(hist['ew']):.2f} rad/s | tilt {np.degrees(np.mean(hist['tilt'])):.1f} deg | "
                   f"falls {hist['falls']}/{hist['ends']} | std {actor.log_std.exp().mean():.3f}")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            hist = {"r": [], "ev": [], "ew": [], "tilt": [], "ends": 0, "falls": 0}
        if it % 50 == 0:
            save()
    if args.benchmark:
        rate = total_steps / (time.time() - start)
        print(f"\nThis computer: {rate:.0f} steps/s with {args.workers} simulator processes "
              f"(the cloud machine does ~1770/s). One 8-hour night = {rate * 8 * 3600 / 1e6:.0f} million steps "
              f"= {rate * 8 * 3600 * 0.02 / 3600:.0f} hours of practice walking.", flush=True)
        return
    save()
    print("done", flush=True)


if __name__ == "__main__":
    main()
