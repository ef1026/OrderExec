"""Plan9 PPO entry points. The caller owns RUN_ID, source separation and publication."""
from bisect import bisect_left
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
from math import ceil, fsum
from time import perf_counter

import numpy as np
import torch

import evaluate as E
from development.execution.signal_rl import fit as vanilla
from development.execution.signal_twap.executor import NS
from development.execution.common.plan8_registry import SETTINGS, digest, sha, read
from development.execution.common.state import TrackedIOC, market, signal
from development.execution.common.ppo9_policy import Diagnostic, Quantity, center
from development.execution.experiments.plan9.registry import PPO
from development.predict.common.market import HORIZONS

METHODS = dict(enumerate(PPO))
BATCH = vanilla.BATCH


def _module(method):
    return import_module("development.execution." + METHODS[method] + ".executor")


def contract(method, symbol, matched=False):
    if (symbol not in SETTINGS or (symbol == "IM" and method in (6, 7)) or
            (symbol == "ETF" and method == 2) or (matched and method != 0)):
        raise ValueError("invalid PPO, instrument or matched-control combination")
    im = symbol == "IM"
    n = 6 if im else 7
    spec = dict(method=method, module=METHODS[method], symbol=symbol, matched=matched,
                outputs=(n, 4 if im else 6, 2, n+1, 9, 4 if im else 6, 5, 4, 3, n, n, n, 2*n-1)[method],
                fallback="E0", inference="argmax, smaller amount, first index",
                optimizer="Adam", lr=3e-4, clip=.2, value=.5, entropy=.01, max_grad_norm=.5,
                parent_batch=BATCH, passes=4, minibatch=BATCH, discount=1.,
                gae=.95 if method or matched else None, epochs_per_stage=10,
                hidden=[64, 64], activation="tanh", stages=["main"])
    module = _module(method)
    if method == 1:
        spec.update(offsets=list(module.OFFSETS[symbol]))
    elif method == 2:
        spec.update(wait_if="14-slot > remaining")
    elif method == 3:
        spec.update(inference="joint argmax, smaller amount", gate="wait or positive")
    elif method == 4:
        spec.update(pairs=[list(p) for p in module.pairs(symbol)], requires_delta=True)
    elif method == 5:
        spec.update(e1=list(center(symbol)), experts=["E0", "E1", "E2", "E6"] +
                    ([] if im else ["E5_full", "E5_short"]))
    elif method == 6:
        spec.update(base="E5_full", offsets=list(module.OFFSETS))
    elif method == 7:
        spec.update(inference="trade if p>0.5, conditional Beta mean, half-lot ties down",
                    shapes="1 + softplus", positive_interval="[lot,min(remaining,max_child)]")
    elif method == 8:
        spec.update(inference="argmax, TAKE before MAKE before WAIT", ttl_seconds=.5 if im else 3)
    elif method == 9:
        spec.update(hidden=[32, 64], memory="GRU", minibatch_unit="complete nonempty sequences")
    elif method == 10:
        spec.update(budget="E0 incomplete rate and remaining fraction", dual_init=0., rate=module.RATE)
    elif method == 11:
        spec.update(tail=module.TAIL, risk_weight=module.WEIGHT, threshold="batch policy IS quantile")
    elif method == 12:
        spec.update(stages=["low", "high"], block_slots=4, goal_offsets=[-1, 0, 1],
                    low="WAIT or positive clipped E8 quantity with TAKE/MAKE", high_outputs=3)
    return spec


class _E0(TrackedIOC):
    def reset(self, order):
        super().reset(order)
        self.observations = []

    def choose_target(self, state, scheduled, now):
        if state.remaining:
            z = market(state, scheduled, self.duration_ns / NS, self.last_qty, self.last_ts)
            self.observations.append((now, z))
        return super().choose_target(state, scheduled, now)


def _episode(case, algo):
    _, o, w, after = case
    fills, children = E.simulate(o, w, algo, E.Sim(fill="queue"))
    result = E.measure(o, E.INSTRUMENTS[o.symbol], w, after, fills, children)
    left = o.quantity - result["filled"]
    price = result["arrival_mid"]
    scale = o.sign * 1e4 / (price * o.quantity)
    increments = [(t, q*(p-price)*scale) for t, q, p, *_ in fills]
    if left:
        end = next(t for t in reversed(w) if t.mid is not None)
        cleanup = (end.asks if o.sign > 0 else end.bids)[0][0]
        increments.append((o.deadline, left*(cleanup-price)*scale))
    return result["is_bps"], increments, left


def e0(cases):
    """Source-independent reference, built once per symbol/day and reusable by window."""
    algo = _E0(**SETTINGS[cases[0][1].symbol])
    result = {}
    for case in cases:
        cost, charges, left = _episode(case, algo)
        result[case[0]] = cost, charges, left, algo.observations
    if len(result) != len(cases):
        raise ValueError("duplicate PPO parent")
    return result


def _sorted(cases):
    return sorted(cases, key=lambda c: (c[1].deadline // (86400 * NS), c[0]))


def prepare(cases, provider, reference=None):
    """Fit scales exclusively on this source/window's usable E0 states."""
    if getattr(provider, "zero", False) and not provider.blind:
        raise ValueError("Zero reuses the source policy and must not fit separate scales")
    cases = _sorted(cases)
    if reference is None:
        reference = e0(cases)
    rows, controls, keys = [], [], []
    costs = np.zeros(2)
    support = 0
    symbol = cases[0][1].symbol
    for pid, o, _, _ in cases:
        if o.symbol != symbol:
            raise ValueError("mixed symbols in PPO training window")
        cost, charges, left, observations = reference[pid]
        controls.append((cost, charges))
        keys.append(pid)
        costs[0] += left > 0
        costs[1] += left/o.quantity
        before = len(rows)
        for ts, z in observations:
            values, mask, _ = signal(provider, ts, o.deadline, o.sign)
            if any(mask):
                rows.append(z if provider.blind else z+values+mask)
        support += len(rows) > before
    if not rows or len(set(keys)) != len(keys):
        raise ValueError("no valid PPO state or duplicate parent")
    x = np.asarray(rows)
    mean, scale = x.mean(0), x.std(0)
    constant = np.ptp(x, axis=0) == 0
    scale[constant], mean[constant] = 1., x[0, constant]
    fields = list(vanilla.FIELDS)
    if not provider.blind:
        fields.extend(f"{prefix}_{h}s" for prefix in ("signed_ticks", "mask") for h in HORIZONS[symbol])
    prep = dict(source=provider.source, symbol=symbol, fields=fields, mean=mean.tolist(), scale=scale.tolist(),
                e0_states=len(x), e0_parents=support, budget=(costs/len(cases)).tolist(),
                states_sha256=sha256(x.tobytes()).hexdigest(), parents_sha256=digest(keys),
                costs_sha256=digest([float(c[0]) for c in controls]))
    return dict(prep=prep, controls=controls, keys=keys)


def rewards(boundaries, control, policy):
    """Fills at boundary t belong to the preceding action. Include the prefix and cleanup."""
    out = [0.] * max(1, len(boundaries))
    for sign, (_, events) in ((1, control), (-1, policy)):
        for ts, amount in events:
            out[max(0, bisect_left(boundaries, ts)-1)] += sign*amount
    if abs(fsum(out) - (control[0]-policy[0])) > 1e-9:
        raise ArithmeticError("segmented PPO reward differs from terminal IS difference")
    return out


def gae(steps, amounts):
    """Lambda returns. The PPO updater subtracts the fixed old V to obtain advantages."""
    target = [0.] * len(steps)
    nxt = 0.
    for i in range(len(steps)-1, -1, -1):
        target[i] = amounts[i] + nxt
        nxt = .95*target[i] + .05*float(steps[i][4])
    return target


def _artifact(weights, prep, spec, stage):
    result = dict(symbol=spec["symbol"], method=spec["method"], matched=spec["matched"], stage=stage)
    if stage == "main":
        result.update(vanilla._artifact(weights[stage], prep))
    else:
        result.update(vanilla._artifact({}, prep))
        for name, tensors in weights.items():
            result[name] = {k: v.numpy() for k, v in tensors.items()}
    return result


def build(provider, artifact, trace=True):
    cls = Quantity if artifact["matched"] else _module(artifact["method"]).Executor
    if (artifact["source"] != provider.source or
            artifact["symbol"] != getattr(provider, "sym", artifact["symbol"]) or
            len(artifact["mean"]) != (9 if provider.blind else 21)):
        raise ValueError("PPO source or observation dimension mismatch")
    return cls(**SETTINGS[artifact["symbol"]], provider=provider, artifact=artifact, trace=trace)


def diagnostic(provider, artifact, mode, seed=0, trace=True):
    if artifact["method"] != 0 or mode not in ("sample", "expectation", "median", "two_stage"):
        raise ValueError("unknown PPO-00 diagnostic")
    algo = Diagnostic(**SETTINGS[artifact["symbol"]], provider=provider, artifact=artifact, trace=trace)
    algo.mode, algo.rng = mode, np.random.default_rng(seed)
    return algo


def _restore(folder):
    path = folder/"checkpoint.pt"
    if sha(path) != (folder/"checkpoint.sha256").read_text():
        raise ValueError("invalid PPO checkpoint hash")
    return torch.load(path, map_location="cpu", weights_only=True)


def load(folder):
    saved = _restore(folder)
    spec, prep = saved["spec"], read(folder/"preprocessing.json")
    if (saved["prep"] != prep or spec["stages"][-1] != saved["stage"]
            or saved["epoch"] != saved["epochs_per_stage"]):
        raise ValueError("PPO preprocessing or stage mismatch")
    return _artifact(saved["weights"], prep, spec, saved["stage"])


def _special_update(method, net, optimizer, steps, returns, lengths, shuffle):
    """Structured likelihoods and recurrent minibatches use the same clipped PPO loss."""
    module = _module(method)
    columns = list(zip(*steps))
    x, valid, actions, old_lp, old_value = (torch.from_numpy(np.asarray(c)) for c in columns[:5])
    # Preserve sampled coordinates. Rounding u to float32 can give exactly 1.
    extra = torch.tensor(columns[5], dtype=torch.float64) if method == 7 else None
    target = torch.tensor(returns, dtype=torch.float32)
    a = target - old_value
    a = (a - a.mean())/a.std(unbiased=False).clamp_min(1e-8)
    metrics = np.zeros(6)
    for _ in range(4):
        if method == 9:
            batches = module.sequences(net, x, lengths, shuffle)
        else:
            order = torch.randperm(len(steps), generator=shuffle)
            batches = ((idx, net.body(x[idx])) for idx in order.split(BATCH))
        for idx, hidden in batches:
            logits = net.actor(hidden)
            if method == 9:
                dist = torch.distributions.Categorical(logits=logits.masked_fill(~valid[idx], -torch.inf))
                lp, entropy = dist.log_prob(actions[idx]), dist.entropy().mean()
            else:
                lp, entropy = module.likelihood(logits, valid[idx], actions[idx],
                                                 extra[idx] if extra is not None else None)
            delta = lp - old_lp[idx]
            ratio = delta.exp()
            actor = -torch.minimum(ratio*a[idx], ratio.clamp(.8, 1.2)*a[idx]).mean()
            critic = (net.critic(hidden).squeeze(1)-target[idx]).square().mean()
            loss = actor + .5*critic - .01*entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            if not torch.isfinite(torch.nn.utils.parameters_to_vector(net.parameters())).all():
                raise FloatingPointError("non-finite PPO parameters")
            kl = (ratio-1-delta).mean()
            clipped = ((ratio-1).abs() > .2).float().mean()
            metrics += len(idx)*np.array([float(m.detach()) for m in
                                           (actor, critic, entropy, kl, clipped, norm)])
    return metrics / 4


def _epoch(net, optimizer, cases, baseline, algo, order, shuffle, epoch, dual, beta_rows=None):
    start = perf_counter()
    method, stage = algo.artifact["method"], algo.artifact["stage"]
    mc = method == 0 and not algo.artifact["matched"]
    n = len(order)
    budget = np.asarray(baseline["prep"]["budget"])
    thresholds, costs = [], []
    metrics, counts = np.zeros(6), Counter()
    actions = Counter()
    audit = sha256()
    max_error = 0.
    beta_example = None
    for offset in range(0, n, BATCH):
        episodes, lengths, steps, returns = [], [], [], []
        for i in order[offset:offset+BATCH]:
            case = cases[i]
            cost, events, left = _episode(case, algo)
            control = baseline["controls"][i]
            savings = control[0] - cost
            costs.append(cost)
            counts.update(parents_with_actions=int(bool(algo.steps)), incomplete=int(left > 0),
                          unfilled=left, savings=savings, actions=len(algo.steps))
            if mc:
                counts["waits"] += algo.counts["action_0"]
                amounts = [savings]
            else:
                counts["waits"] += algo.counts["waits"]
                amounts = rewards(algo.times, control, (cost, events))
            max_error = max(max_error, abs(fsum(amounts)-savings))
            episodes.append((algo.steps, amounts, left, case[1].quantity))
            if beta_rows is not None:
                beta_rows.extend((i,ts,step[5][0],step[3]) for ts,step in zip(algo.times,algo.steps,strict=True)
                                 if step[2] and step[5][1])
            actions.update(s[2] for s in algo.steps)
        if method == 11:
            risk, threshold = _module(11).penalties(costs[offset:])
            thresholds.append(threshold)
        for j, (seq, amounts, left, total) in enumerate(episodes):
            penalty = 0.
            if method == 10:
                penalty = _module(10).penalty(dual, np.array([float(left>0), left/total]), budget)
            if method == 11:
                amounts = [(1-_module(11).WEIGHT)*r for r in amounts]
                penalty = float(risk[j])
            amounts[-1] -= penalty
            counts["objective"] += fsum(amounts)
            counts["penalty"] += penalty
            if not seq:
                continue
            lengths.append(len(seq))
            steps.extend(seq)
            returns.extend([amounts[0]]*len(seq) if mc else gae(seq, amounts))
        audit.update(np.asarray(costs[offset:], np.float64).tobytes())
        audit.update(np.asarray(returns, np.float64).tobytes())
        if method == 7:
            samples = [(s[5][0], s[3]) for s in steps if s[2] and s[5][1]]
            audit.update(np.asarray(samples, np.float64).tobytes())
            counts["beta_samples"] += len(samples)
            if beta_example is None and samples:
                beta_example = dict(fraction=float(samples[0][0]), log_prob=float(samples[0][1]))
        if not steps:
            counts["empty_batches"] += 1
            continue
        metrics += (_special_update(method, net, optimizer, steps, returns, lengths, shuffle)
                    if method in (3, 7, 9) else vanilla._update(net, optimizer, steps, returns, shuffle))
        counts["updates"] += 4*ceil((len(lengths) if method == 9 else len(steps))/BATCH)
    q95 = np.percentile(costs, 95)
    tail = [c for c in costs if c >= q95]
    names = ("actor_loss", "critic_mse", "entropy", "approx_kl", "clip_fraction", "grad_norm")
    averages = (metrics/counts["actions"]).tolist() if counts["actions"] else [None]*6
    return dict(stage=stage, epoch=epoch, seconds=perf_counter()-start, parents=n,
                actions=counts["actions"], action_counts=[actions[i] for i in range(net.actor.out_features)],
                waits=counts["waits"], updates=counts["updates"], empty_batches=counts["empty_batches"],
                parents_with_actions=counts["parents_with_actions"], completion_rate=1-counts["incomplete"]/n,
                unfilled=counts["unfilled"], reward_bps=counts["savings"]/n,
                objective_bps=counts["objective"]/n, penalty_bps=counts["penalty"]/n,
                is_bps=fsum(costs)/n, cvar95_bps=fsum(tail)/len(tail), tail_n=len(tail),
                lambda_incomplete=float(dual[0]) if method == 10 else None,
                lambda_remaining=float(dual[1]) if method == 10 else None,
                threshold_bps=fsum(thresholds)/len(thresholds) if thresholds else None,
                beta_samples=counts["beta_samples"] if method == 7 else None, beta_example=beta_example,
                max_reward_error_bps=max_error, trajectory_sha256=audit.hexdigest(), **dict(zip(names, averages)))


def fit(method, cases, provider, folder, seed, epochs=10, *, matched=False, baseline=None, writer=None, retain_samples=True):
    """Fixed seeded updates. Only completed epoch boundaries are resumed."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cases = _sorted(cases)
    spec = contract(method, cases[0][1].symbol, matched)
    if baseline is None:
        baseline = prepare(cases, provider)
    prep = baseline["prep"]
    if ((getattr(provider, "zero", False) and not provider.blind)
            or baseline["keys"] != [c[0] for c in cases] or prep["source"] != provider.source
            or prep["symbol"] != spec["symbol"] or epochs < 1):
        raise ValueError("PPO reference window, source or epoch mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    width = len(prep["fields"])
    if method == 12:
        networks = dict(low=vanilla._network(width+2, spec["outputs"]), high=vanilla._network(width, 3))
    else:
        initialize = _module(9).network if method == 9 else vanilla._network
        networks = dict(main=initialize(width, spec["outputs"]))
    optimizers = {name: torch.optim.Adam(net.parameters(), lr=3e-4) for name, net in networks.items()}
    parent_rng = np.random.default_rng(seed)
    sampler = np.random.default_rng([seed, 1])
    shuffle = torch.Generator().manual_seed(seed)
    checkpoint = folder/"checkpoint.pt"
    history, dual = [], np.zeros(2)
    if checkpoint.exists():
        saved = _restore(folder)
        history = saved["history"]
        if method == 7:
            for entry in history:
                if sha(folder/entry["beta_file"]) != entry["beta_sha256"]:
                    raise ValueError("inconsistent pre-rounding sample history")
        if (saved["spec"] != spec or saved["seed"] != seed or saved["prep"] != prep
                or saved["consumed"] != len(cases) or saved["epoch"] > epochs
                or method == 12 and saved["epochs_per_stage"] != epochs):
            raise ValueError("PPO checkpoint identity or consumption mismatch")
        for _ in history:
            order = parent_rng.permutation(len(cases))
        if (saved["order_sha256"] != sha256(order.tobytes()).hexdigest()
                or saved["parent_rng"] != parent_rng.bit_generator.state):
            raise ValueError("PPO checkpoint order mismatch")
        for name, net in networks.items():
            net.load_state_dict(saved["weights"][name])
            optimizers[name].load_state_dict(saved["optimizers"][name])
        sampler.bit_generator.state = saved["sampler"]
        shuffle.set_state(saved["shuffle"])
        torch.set_rng_state(saved["torch_rng"])
        dual = np.array(saved["dual"])
    vanilla._write(folder, "preprocessing.json", prep)
    weights = {name: net.state_dict() for name, net in networks.items()}
    for stage, net in networks.items():
        completed = sum(e["stage"] == stage for e in history)
        if completed == epochs:
            continue
        algo = build(provider, _artifact(weights, prep, spec, stage), trace=False)
        algo.sampler = sampler
        for epoch in range(completed+1, epochs+1):
            order = parent_rng.permutation(len(cases))
            beta_rows = [] if method == 7 and retain_samples else None
            result = _epoch(net, optimizers[stage], cases, baseline, algo, order, shuffle, epoch, dual,beta_rows)
            if beta_rows is not None:
                # parent indexes address the immutable, sorted training population.
                sample = np.array(beta_rows,dtype=[('parent','<u4'),('time_ns','<i8'),
                                                   ('fraction','<f8'),('log_prob','<f4')])
                if len(sample)!=result['beta_samples']:
                    raise ValueError('lost pre-rounding sample')
                name = f'beta_{epoch:02}.npz'
                with writer if writer is not None else nullcontext():
                    np.savez_compressed(folder/name,samples=sample)
                result.update(beta_file=name,beta_sha256=sha(folder/name))
            history.append(result)
            temp = checkpoint.with_suffix(".tmp")
            payload=dict(spec=spec, seed=seed, prep=prep, stage=stage, epoch=epoch,
                            epochs_per_stage=epochs, consumed=len(order), history=history,
                            weights=weights, optimizers={k: v.state_dict() for k, v in optimizers.items()},
                            order_sha256=sha256(order.tobytes()).hexdigest(), dual=dual.tolist(),
                            parent_rng=parent_rng.bit_generator.state, sampler=sampler.bit_generator.state,
                            torch_rng=torch.get_rng_state(), shuffle=shuffle.get_state())
            with writer if writer is not None else nullcontext():
                torch.save(payload, temp)
                temp.replace(checkpoint)
                (folder/"checkpoint.sha256").write_text(sha(checkpoint))
    loaded = load(folder)
    model_hash = sha256()
    for name, tensors in weights.items():
        for k, v in tensors.items():
            actual = loaded[k] if name == "main" else loaded[name][k]
            np.testing.assert_array_equal(v.numpy(), actual)
            model_hash.update(actual.tobytes())
    summary = dict(method=method, matched=matched, seed=seed, epochs_completed=epochs, parents=len(cases),
                   actions=sum(e["actions"] for e in history), updates=sum(e["updates"] for e in history),
                   trajectories=len(history)*len(cases), reload_verified=True, weights_sha256=model_hash.hexdigest())
    vanilla._write(folder, "reload.json", dict(identical=True, weights_sha256=summary["weights_sha256"]))
    vanilla._write(folder, "training.json", dict(**summary, contract=spec, epochs=history))
    return summary
