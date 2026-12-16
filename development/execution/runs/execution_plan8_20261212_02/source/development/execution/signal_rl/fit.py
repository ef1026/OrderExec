"""E8 queue-only Monte Carlo PPO. Checkpoints commit complete epochs."""
import hashlib
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

import evaluate as E
from development.execution.common.plan8_registry import SETTINGS, sha
from development.predict.common.market import HORIZONS
from .executor import Executor

FIELDS = ("remaining_fraction", "time_fraction", "schedule_gap", "spread_cost_ticks",
          "log_same_lots", "log_opposite_lots", "last_fraction", "elapsed_fraction",
          "missing_last")
BATCH = 256


class _Baseline(Executor):
    def policy(self, state, scheduled, z, detail):
        self.steps.append(z)
        return scheduled, detail


def _episode(case, algo):
    _, order, window, after = case
    fills, children = E.simulate(order, window, algo, E.Sim(fill="queue"))
    return E.measure(order, E.INSTRUMENTS[order.symbol], window, after, fills, children)


def _prepare(cases, clock, provider):
    baseline = _Baseline(**clock, provider=provider, artifact=None)
    fields = list(FIELDS)
    if not provider.blind:
        fields.extend(f"{prefix}_{h}s" for prefix in ("signed_ticks", "mask")
                      for h in HORIZONS[cases[0][1].symbol])
    costs, rows, support = [], [], []
    for case in cases:
        costs.append(_episode(case, baseline)["is_bps"])
        rows.extend(baseline.steps)
        support.append(len(baseline.steps))
    if not rows:
        raise ValueError("no valid E0 state to estimate PPO feature scales")
    x = np.asarray(rows)
    mean, scale = x.mean(0), x.std(0)
    constant = np.ptp(x, axis=0) == 0
    scale[constant], mean[constant] = 1., x[0, constant]
    prep = dict(source=getattr(provider, "source", None), fields=fields,
                mean=mean.tolist(), scale=scale.tolist(),
                missing_before_scaling=0, e0_states=len(rows), e0_parents=sum(bool(n) for n in support))
    return prep, costs, support


def _network(width, actions):
    net = nn.Module()
    net.body = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
    net.actor = nn.Linear(64, actions)
    net.critic = nn.Linear(64, 1)
    return net


def _artifact(weights, prep):
    return dict(source=prep["source"], mean=np.array(prep["mean"]), scale=np.array(prep["scale"]),
                **{name: v.numpy() for name, v in weights.items()})


def load(folder):
    weights = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    prep = json.loads((folder / "preprocessing.json").read_text(encoding="utf8"))
    return _artifact(weights, prep)


def _update(net, optimizer, steps, returns, shuffle):
    """The old actor log probabilities and critic values stay fixed for four passes."""
    x, valid, actions, old_logp, old_v = (torch.from_numpy(np.asarray(col)) for col in zip(*steps))
    g = torch.tensor(returns, dtype=torch.float32)
    advantage = g - old_v
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    metrics = np.zeros(6)
    for _ in range(4):
        order = torch.randperm(len(g), generator=shuffle)
        for idx in order.split(BATCH):
            h = net.body(x[idx])
            logits = net.actor(h).masked_fill(~valid[idx], -torch.inf)
            log_probs = logits.log_softmax(1)
            lp = log_probs.gather(1, actions[idx, None]).squeeze(1)
            delta = lp - old_logp[idx]
            ratio = delta.exp()
            actor = -torch.minimum(ratio * advantage[idx],
                                   ratio.clamp(0.8, 1.2) * advantage[idx]).mean()
            critic = (net.critic(h).squeeze(1) - g[idx]).square().mean()
            entropy = -(log_probs.exp() * log_probs.masked_fill(~valid[idx], 0.)).sum(1).mean()
            loss = actor + 0.5 * critic - 0.01 * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            if not torch.isfinite(nn.utils.parameters_to_vector(net.parameters())).all():
                raise FloatingPointError("non-finite PPO weights")
            kl = (ratio - 1 - delta).mean()
            clipped = ((ratio - 1).abs() > .2).float().mean()
            metrics += len(idx) * np.array([float(m.detach()) for m in
                                            (actor, critic, entropy, kl, clipped, norm)])
    return metrics / 4


def _epoch(net, optimizer, cases, costs, algo, order, shuffle, folder, epoch):
    start = time.perf_counter()
    rows, empty = [], []
    metrics = np.zeros(6)
    hist = np.zeros(net.actor.out_features, dtype=int)
    for offset in range(0, len(order), BATCH):
        steps, returns = [], []
        for i in order[offset:offset+BATCH]:
            result = _episode(cases[i], algo)
            g = costs[i] - result["is_bps"]
            rows.append(dict(parent_id=cases[i][0], actions=len(algo.steps),
                             e0_is_bps=costs[i], is_bps=result["is_bps"], reward_bps=g,
                             unfilled=result["quantity"] - result["filled"]))
            steps.extend(algo.steps)
            returns.extend([g] * len(algo.steps))
        if not steps:
            empty.append(offset // BATCH)
            continue
        hist += np.bincount([s[2] for s in steps], minlength=len(hist))
        metrics += _update(net, optimizer, steps, returns, shuffle)
    pq.write_table(pa.Table.from_pylist(rows), folder / f"episodes_{epoch:02d}.parquet")
    actions = int(hist.sum())
    fields = ("actor_loss", "critic_mse", "entropy", "approx_kl", "clip_fraction", "grad_norm")
    losses = dict(zip(fields, (metrics / actions).tolist() if actions else [None] * len(fields)))
    return dict(epoch=epoch, seconds=time.perf_counter() - start, actions=actions,
                action_counts=hist.tolist(), empty_batches=empty, parents=len(rows),
                parents_with_actions=sum(bool(r["actions"]) for r in rows),
                completion_rate=sum(r["unfilled"] == 0 for r in rows) / len(rows),
                unfilled=sum(r["unfilled"] for r in rows),
                reward_bps=sum(r["reward_bps"] for r in rows) / len(rows),
                is_bps=sum(r["is_bps"] for r in rows) / len(rows), **losses)


def _write(folder, name, payload):
    (folder / name).write_text(json.dumps(payload, allow_nan=False), encoding="utf8")


def fit(cases, provider, folder, seed, epochs=10):
    """Sort by trading date and stable parent id. Publish last epoch only."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    cases = sorted(cases, key=lambda c: (c[1].deadline // (86400 * E.SEC), c[0]))
    symbol = cases[0][1].symbol
    clock = SETTINGS[symbol]
    prep, costs, support = _prepare(cases, clock, provider)
    keys = [c[0] for c in cases]
    identity = hashlib.sha256(json.dumps([seed, keys, costs, support, prep],
                                          allow_nan=False).encode()).hexdigest()
    net = _network(len(prep["fields"]), 6 if symbol == "IM" else 7)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4, betas=(.9, .999),
                                 eps=1e-8, weight_decay=0.)
    parent_rng = np.random.default_rng(seed)
    sampler = np.random.default_rng([seed, 1])
    shuffle = torch.Generator().manual_seed(seed)
    checkpoint = folder / "checkpoint.pt"
    history = []
    if checkpoint.exists():
        if sha(checkpoint) != (folder / "checkpoint.sha256").read_text():
            raise ValueError("PPO checkpoint checksum mismatch")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        history = saved["history"]
        if (saved["identity"] != identity or saved["consumed"] != len(cases)
                or not 0 < len(history) <= epochs or history[-1]["epoch"] != len(history)):
            raise ValueError("incompatible PPO checkpoint")
        for _ in history:
            order = parent_rng.permutation(len(cases)).tolist()
        if saved["order"] != order or saved["parent_rng"] != parent_rng.bit_generator.state:
            raise ValueError("PPO parent order changed")
        net.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.bit_generator.state = saved["sampler"]
        shuffle.set_state(saved["shuffle"])
        torch.set_rng_state(saved["torch_rng"])
    _write(folder, "preprocessing.json", prep)
    pq.write_table(pa.table(dict(parent_id=keys, e0_is_bps=costs, e0_states=support)),
                   folder / "samples.parquet")
    # NumPy views share the current CPU weights throughout sampling and Adam updates.
    algo = Executor(**clock, provider=provider, artifact=_artifact(net.state_dict(), prep))
    algo.sampler = sampler
    for epoch in range(len(history) + 1, epochs + 1):
        order = parent_rng.permutation(len(cases)).tolist()
        history.append(_epoch(net, optimizer, cases, costs, algo, order, shuffle, folder, epoch))
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(identity=identity, weights=net.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, consumed=len(order), order=order,
                        parent_rng=parent_rng.bit_generator.state, sampler=sampler.bit_generator.state,
                        torch_rng=torch.get_rng_state(), shuffle=shuffle.get_state()), temp)
        temp.replace(checkpoint)
        (folder / "checkpoint.sha256").write_text(sha(checkpoint))
    torch.save(net.state_dict(), folder / "policy.pt")
    saved = load(folder)
    for name, expected in algo.artifact.items():
        np.testing.assert_array_equal(saved[name], expected)
    _write(folder, "reload.json", dict(identical=True, checked=list(saved)))
    dates = np.array([c[1].deadline for c in cases], dtype="datetime64[ns]").astype("datetime64[D]")
    summary = dict(seed=seed, epochs_completed=epochs, trajectories=epochs*len(cases),
                   parents=len(keys), dates=np.unique(dates).astype(str).tolist(),
                   actions=sum(e["actions"] for e in history), reload_verified=True)
    _write(folder, "training.json", dict(**summary, epochs=history))
    return summary
