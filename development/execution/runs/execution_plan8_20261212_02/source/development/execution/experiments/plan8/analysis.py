"""Plan8 §12. Paired parent-order statistics, day bootstrap and acceptance."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from development.execution.common.plan8_registry import read, sha

BOOTSTRAPS = 2000
TOL = 1e-10
KEY = ["symbol", "contract", "day", "nominal_ns", "start_ns", "deadline_ns", "side", "quantity"]
MEANS = ["is_net_bps", "fill_rate", "sweep_share", "maker_share", "children", "cancels",
         "finish_seconds", "pre_tail_remaining", "maker_markout5_bps"]
METRICS = ["mean_is_bps", "p95_bps", "cvar95_bps", "completion_rate", "unfilled", "day_mean_bps"]
DELTAS = ["saving_bps", "p95_saving_bps", "cvar95_saving_bps", "completion_gain",
          "unfilled_reduction", "day_saving_bps"]
COLUMNS = KEY + MEANS + ["run_id", "split", "strategy_id", "fill", "parent_id", "is_bps",
                         "unfilled", "completed", "filled", "cancel_qty",
                         "order_hash", "fill_hash", "behavior_hash"]
IDENTITY = ["strategy_id", "method_id", "symbol", "variant", "source", "source_kind",
            "policy_seed", "predictor_seed", "signal_mode", "historical", "input_group"]


def validate_day(df, parents, ids, run_id, split):
    """Compare all identity fields to the independent common parent manifest."""
    if parents.duplicated(KEY).any() or parents.parent_id.duplicated().any():
        raise ValueError("duplicate common parent")
    if df.duplicated(["strategy_id", "fill", "parent_id"]).any():
        raise ValueError("duplicate result parent")
    if not (df.run_id.eq(run_id).all() and df.split.eq(split).all()):
        raise ValueError("wrong run or split")
    expected = pd.MultiIndex.from_product([ids, ["queue", "cross"], parents.parent_id])
    actual = pd.MultiIndex.from_frame(df[["strategy_id", "fill", "parent_id"]])
    if not expected.equals(actual):
        missing, extra = expected.difference(actual), actual.difference(expected)
        raise ValueError(f"missing={len(missing)} {missing[:1]}, extra={len(extra)} {extra[:1]}")
    for key in KEY:
        if not np.array_equal(df[key].to_numpy().reshape(-1, len(parents)),
                              np.broadcast_to(parents[key].to_numpy(), (2*len(ids), len(parents)))):
            raise ValueError(f"parent key mismatch: {key}")
    if not (np.isfinite(df.is_bps).all() and df.completed.eq(df.unfilled.eq(0)).all()
            and df.unfilled.between(0, df.quantity).all() and df.filled.eq(df.quantity-df.unfilled).all()):
        raise ValueError("invalid cost or completion")
    if df[["order_hash", "fill_hash", "behavior_hash"]].isna().any().any():
        raise ValueError("missing behavior hash")


def frames(root, split, symbol, days, specs, paths):
    ids = sorted(specs)
    pieces = []
    for day in days:
        common = read(root/"parents"/symbol/day/"parents.json")["parents"]
        if not common:
            raise ValueError(f"empty parent day: {symbol} {day}")
        parents = pd.DataFrame(common).sort_values("parent_id")
        if not (parents.symbol.eq(symbol) & parents.day.eq(day)).all():
            raise ValueError(f"wrong parent date or symbol: {symbol} {day}")
        batches = paths[symbol, day]
        if sorted(batches) != sorted({s["batch"] for s in specs.values()}):
            raise ValueError(f"batch mismatch: {symbol} {day}")
        parts = []
        for batch, path in batches.items():
            part = pd.read_parquet(path/"parents.parquet", columns=COLUMNS, use_threads=False)
            if set(part.strategy_id) != {sid for sid in ids if specs[sid]["batch"] == batch}:
                raise ValueError(f"strategy batch mismatch: {path}")
            parts.append(part)
        df = pd.concat(parts, ignore_index=True).sort_values(
            ["strategy_id", "fill", "parent_id"], ascending=[True, False, True])
        validate_day(df, parents, ids, root.name, split)
        pieces.append(df.drop(columns=KEY[:2]+KEY[3:6]+["run_id", "split", "parent_id", "filled"]))
    data = pd.concat(pieces, ignore_index=True)
    del pieces
    groups = data.groupby(["strategy_id", "fill"], sort=False).indices
    for sid in ids:
        if specs[sid]["method_id"] != "E7":
            for col in ("order_hash", "fill_hash", "behavior_hash", "is_bps", "unfilled"):
                v = data[col].to_numpy()
                if not np.array_equal(v[groups[sid,"queue"]], v[groups[sid,"cross"]]):
                    raise ValueError(f"IOC mismatch: {sid}, {col}")
    return {(sid, fill): {c: data[c].to_numpy()[ix] for c in data if c not in ("strategy_id", "fill")}
            for (sid, fill), ix in groups.items()}


def bootstrap_days(n):
    draws = np.random.default_rng(0).integers(n, size=(BOOTSTRAPS, n))
    counts = np.zeros_like(draws, dtype=np.int32)
    np.add.at(counts, (np.arange(BOOTSTRAPS)[:, None], draws), 1)
    return counts


def bootstrap(cost, done, unfilled, day, weights):
    """One multiplicity per market day, never independent order or seed draws."""
    sizes = np.bincount(day)
    n = weights @ sizes
    daily = np.bincount(day, cost)
    means = weights @ daily / n
    completion = (weights @ np.bincount(day, done)) / n
    unfilled_total = weights @ np.bincount(day, unfilled)
    day_means = weights @ (daily / sizes) / len(sizes)

    # Sort once. Top decile normally contains the entire resampled tail.
    order = np.argsort(-cost)
    sorted_cost, sorted_day = cost[order], day[order]
    rank = (n-1)*.95
    low = n-1-np.floor(rank).astype(int)
    high = n-1-np.ceil(rank).astype(int)
    frac = rank - np.floor(rank)
    p95 = np.empty(len(weights))
    cvar = np.empty(len(weights))
    for start in range(0, len(weights), 128):
        sl = slice(start, start+128)
        width = max(1, len(cost)//10)
        while True:
            counts = weights[sl][:, sorted_day[:width]].cumsum(axis=1, dtype=np.int32)
            if (counts[:, -1] > low[sl]).all():
                break
            width = min(len(cost), width*2)
        a = sorted_cost[(counts > low[sl,None]).argmax(axis=1)]
        b = sorted_cost[(counts > high[sl,None]).argmax(axis=1)]
        f = frac[sl]
        p95[sl] = np.where(f < .5, a+(b-a)*f, b-(b-a)*(1-f))
        # Include all ties at each sample's own interpolated P95.
        stop = np.searchsorted(-sorted_cost, -p95[sl], side="right")
        width = int(stop.max())
        multiplicity = weights[sl][:, sorted_day[:width]]
        multiplicity *= np.arange(width) < stop[:,None]
        cvar[sl] = (multiplicity @ sorted_cost[:width]) / multiplicity.sum(axis=1)
    return np.column_stack((means, p95, cvar, completion, unfilled_total, day_means))


def summary(data, ix):
    x = data["is_bps"][ix]
    done = data["completed"][ix]
    p50, p95 = np.quantile(x, [.5, .95])
    result = dict(parents=len(x), mean_is_bps=x.mean(), p50_bps=p50, p95_bps=p95,
                  cvar95_bps=x[x >= p95].mean(), completion_rate=done.mean(),
                  incomplete=int((~done).sum()), unfilled=int(data["unfilled"][ix].sum()),
                  cancel_qty=int(data["cancel_qty"][ix].sum()))
    for name in MEANS:
        values = np.asarray(data[name][ix], dtype=float)
        valid = np.isfinite(values)
        result[name] = values[valid].mean() if valid.any() else None
        if name in ("finish_seconds", "maker_share", "maker_markout5_bps"):
            result[name+"_n"] = int(valid.sum())
    return result


def interval(samples, names):
    lower, upper = np.quantile(samples, [.025, .975], axis=0)
    return {name+suffix: v for suffix, values in (("_low", lower), ("_high", upper))
            for name, v in zip(names, values)}


def failures(candidate, control):
    reasons = []
    if control["mean_is_bps"] - candidate["mean_is_bps"] <= TOL:
        reasons.append("mean_is")
    if candidate["cvar95_bps"] > control["cvar95_bps"] + TOL:
        reasons.append("cvar95")
    if candidate["incomplete"] > control["incomplete"]:
        reasons.append("completion")
    if candidate["unfilled"] > control["unfilled"]:
        reasons.append("unfilled")
    return ",".join(reasons)


def controls(spec, index):
    """Select controls by registered identities, preserving predictor and policy seeds."""
    method, src, variant, seed = (spec[k] for k in ("method_id", "source", "variant", "policy_seed"))
    if method == "E0":
        return {}
    refs = {"e0": index["E0", "main", "none", None, "normal"]}
    if spec["historical"] or spec["signal_mode"] != "normal" or src == "none":
        return refs
    im = spec["symbol"] == "IM"
    main = ("g16_b1" if src == "ridge" else "g8_b1") if im else "g4_b2"
    refs["e1"] = index["E1", main, src, None, "normal"]
    if not im:
        refs["e1_quality"] = index["E1", "g5_b2.7", src, None, "normal"]
    if method in ("E3", "E4", "E7", "E8"):
        refs["zero"] = index[method, variant, src, seed, "zero"]
        refs["blind"] = index[method, variant, "blind", seed, "blind"]
    elif src != "oracle":
        refs["zero"] = index[method, variant, "zero", seed, "zero"]
    if method == "E7":
        refs["make"] = index[method, "make", "none", None, "normal"]
    if method == "E4":
        refs["e3"] = index["E3", "main", src, None, "normal"]
    if method == "E5" and variant == "full":
        refs["short"] = index["E5", "short", src, None, "normal"]
        refs["rollout"] = index["E6", "main", src, None, "normal"]
    return {k: v for k, v in refs.items() if v != spec["strategy_id"]}


def seed_rows(groups):
    """All replicas retain every seed. Compute tails before averaging strategies."""
    rows = []
    for _, members in groups.items():
        meta = members[0][0]
        names = METRICS if meta["comparison"] == "absolute" else DELTAS
        by_predictor = defaultdict(list)
        for spec, point, samples in members:
            by_predictor[spec["predictor_seed"]].append((point, samples))
        base = {k: meta[k] for k in ("split", "symbol", "fill", "method_id", "variant",
                                      "source_kind", "signal_mode", "historical", "comparison")}
        means, draws = [], []
        for predictor, values in by_predictor.items():
            points, boot = zip(*values)
            average, sample = np.mean(points, axis=0), np.mean(boot, axis=0)
            means.append(average)
            draws.append(sample)
            if len(points) > 1:
                rows.append(dict(base, level="policy", predictor_seed=predictor, n=len(points),
                                 **dict(zip(names, average)), **interval(sample, names),
                                 **{k+"_policy_sd": v for k,v in zip(names, np.std(points,axis=0,ddof=1))}))
        row = dict(base, level="pooled", n=len(members), **dict(zip(names, np.mean(means, axis=0))),
                   **interval(np.mean(draws, axis=0), names))
        if len(means) > 1:
            row.update({k+"_predictor_sd": v for k,v in zip(names, np.std(means,axis=0,ddof=1))})
        rows.append(row)
    return rows


def retention(rows, pooled):
    """Use only like-for-like E0 denominators with positive lower day bound."""
    def key(row):
        return (row["symbol"], row["fill"], row["method_id"], row["variant"],
                None if pooled else row["policy_seed"])

    savings = [r for r in rows if r["comparison"] == "e0" and r["signal_mode"] == "normal"
               and not r["historical"] and (not pooled or r["level"] == "pooled")]
    oracle = {key(r): r for r in savings if r["source_kind"] == "oracle"}
    for row in savings:
        if row["source_kind"] not in ("ridge", "mlp"):
            continue
        ref = oracle[key(row)]
        row["oracle_saving_bps"] = ref["saving_bps"]
        row["oracle_gap_bps"] = ref["saving_bps"] - row["saving_bps"]
        if ref["saving_bps_low"] > 0 and ref["saving_bps"] > TOL:
            row["oracle_retention"] = row["saving_bps"]/ref["saving_bps"]
        else:
            row["retention_missing"] = "oracle_saving_not_positive_or_uncertain"


def summarize_fill(split, symbol, fill, specs, frames_by_key, days, weights, tables):
    index = {(s["method_id"], s["variant"], s["source"], s["policy_seed"], s["signal_mode"]): sid
             for sid, s in specs.items()}
    if len(index) != len(specs):
        raise ValueError("duplicate strategy identity")
    data = {sid: frames_by_key[sid,fill] for sid in specs}
    first = next(iter(data.values()))
    day = pd.Categorical(first["day"], categories=days).codes.astype(int)
    months = np.array([d[:7] for d in days])[day]
    day_groups = [(d, np.flatnonzero(day == i)) for i,d in enumerate(days)]
    subgroups = [("side", side, np.flatnonzero(first["side"] == side)) for side in ("BUY", "SELL")]
    subgroups += [("month", m, np.flatnonzero(months == m)) for m in np.unique(months)]
    totals, samples, groups = {}, {}, defaultdict(list)

    def register(meta, comparison, point, boot):
        key = (meta["method_id"], meta["variant"], meta["source_kind"], meta["signal_mode"], comparison)
        groups[key].append((dict(meta, comparison=comparison), point, boot))

    for sid, spec in specs.items():
        meta = dict(split=split, fill=fill, **{k: spec[k] for k in IDENTITY})
        d = data[sid]
        for kind, label, ix in subgroups:
            if len(ix):
                tables["groups"].append(dict(meta, group=kind, label=label, **summary(d, ix)))
        daily = [dict(split=split, symbol=symbol, fill=fill, strategy_id=sid, day=date,
                      **summary(d, ix)) for date, ix in day_groups]
        tables["daily"].extend(daily)
        row = dict(meta, **summary(d, slice(None)),
                   day_mean_bps=np.mean([r["mean_is_bps"] for r in daily]))
        draws = bootstrap(d["is_bps"], d["completed"], d["unfilled"], day, weights)
        row.update(interval(draws, METRICS))
        totals[sid], samples[sid] = row, draws
        tables["summary"].append(row)
        register(meta, "absolute", np.array([row[k] for k in METRICS]), draws)

    direction = np.array([1., 1., 1., -1., 1., 1.])
    for sid, spec in specs.items():
        meta = dict(split=split, fill=fill, **{k: spec[k] for k in IDENTITY})
        current, d = totals[sid], data[sid]
        refs = controls(spec, index)
        qualification = dict(meta, pass_e0=False, pass_e1=False)
        for label, ref in refs.items():
            control, other = totals[ref], data[ref]
            delta = np.array([control[k] - current[k] for k in METRICS])*direction
            draws = (samples[ref] - samples[sid])*direction
            errors = failures(current, control)
            row = dict(meta, comparison=label, control_id=ref, passed=not errors, failures=errors,
                       candidate_is_bps=current["mean_is_bps"], control_is_bps=control["mean_is_bps"],
                       **dict(zip(DELTAS, delta)), **interval(draws, DELTAS))
            row.update(interval_support=row["saving_bps_low"] > 0,
                       order_change_rate=np.mean(other["order_hash"] != d["order_hash"]),
                       fill_change_rate=np.mean(other["fill_hash"] != d["fill_hash"]))
            if label in ("e0", "e1"):
                qualification["pass_"+label] = not errors
                qualification["failures_"+label] = errors
            tables["comparisons"].append(row)
            register(meta, label, delta, draws)
        if "zero" in refs:
            e0, zero, real = data[refs["e0"]]["is_bps"], data[refs["zero"]]["is_bps"], d["is_bps"]
            difference = np.abs((e0-real) - ((e0-zero)+(zero-real)))
            if difference.max() > TOL:
                raise ArithmeticError(f"parent decomposition: {sid}")
            tables["attribution"].append(dict(meta, zero_id=refs["zero"],
                e0_minus_zero_bps=np.mean(e0-zero), zero_minus_signal_bps=np.mean(zero-real),
                saving_bps=np.mean(e0-real), max_error_bps=difference.max()))
        real_signal = (spec["source_kind"] in ("ridge", "mlp") and not spec["historical"]
                       and spec["signal_mode"] == "normal")
        qualification["eligible_signal"] = real_signal
        qualification["upgrade"] = real_signal and qualification["pass_e0"] and qualification["pass_e1"]
        tables["qualification"].append(qualification)
    tables["seed_summary"].extend(seed_rows(groups))


def qualify(table, root, split):
    key = ["strategy_id", "fill"]
    grouping = ["symbol", "method_id", "variant", "source_kind", "signal_mode"]
    table["all_seeds_both_fills"] = table.groupby(grouping)["upgrade"].transform("all")
    if split == "historical_review":
        prior = pd.read_csv(root/"analysis"/"execution_validation"/"qualification.csv")
        if (prior.duplicated(key).any() or not prior.split.eq("execution_validation").all()
                or set(map(tuple, prior[key].values)) != set(map(tuple, table[key].values))):
            raise ValueError("validation qualification keys mismatch")
        lookup = prior.set_index(key).upgrade
        table["validation_upgrade"] = lookup.loc[pd.MultiIndex.from_frame(table[key])].to_numpy()
        table["both_periods"] = table.upgrade & table.validation_upgrade
        table["historical_continuity"] = table.groupby(grouping)["both_periods"].transform("all")
    return table


def analyze(root: Path, split: str, folder: Path, paths: list[Path]):
    """Read pre-verified batch directories. The coordinator owns commit and hashes."""
    folder.mkdir(parents=True, exist_ok=True)
    registry = read(root/"registry.json")["strategies"]
    dates = read(root/"manifest.json")["dates"][split]
    parts = defaultdict(dict)
    for path in paths:
        sym, date, batch = path.parts[-3:]
        if sym not in dates or date not in dates[sym] or batch in parts[sym,date]:
            raise ValueError(f"unexpected or duplicate batch: {path}")
        parts[sym,date][batch] = path
    if set(dates) != {s["symbol"] for s in registry} or len({s["strategy_id"] for s in registry}) != len(registry):
        raise ValueError("strategy registry mismatch")
    tables = defaultdict(list)
    for symbol, days in dates.items():
        if not days or len(set(days)) != len(days):
            raise ValueError("empty or duplicate day list")
        specs = {s["strategy_id"]: s for s in registry if s["symbol"] == symbol}
        data = frames(root, split, symbol, days, specs, parts)
        weights = bootstrap_days(len(days))
        np.savez_compressed(folder/f"bootstrap_{symbol}.npz", days=np.array(days), counts=weights, seed=0)
        for fill in ("queue", "cross"):
            summarize_fill(split, symbol, fill, specs, data, days, weights, tables)
        del data
    retention(tables["comparisons"], pooled=False)
    retention(tables["seed_summary"], pooled=True)
    output = dict(rows=sum(int(r["parents"]) for r in tables["summary"]))
    for name, values in tables.items():
        table = pd.DataFrame(values)
        if name == "qualification":
            table = qualify(table, root, split)
        if name == "comparisons":
            output["history"] = "history.csv"
            table.loc[table.historical].to_csv(folder/output["history"], index=False)
        if name in ("daily", "groups"):
            output[name] = name+".parquet"
            table.to_parquet(folder/output[name], index=False)
        else:
            output[name] = name+".csv"
            table.to_csv(folder/output[name], index=False)
    return output


# Report code is imported without pyplot by statistics workers. Only P5 renders figures.
PERIODS = {"execution_validation": "开发验证", "historical_review": "历史复核"}
METHOD = {"E1":"Adaptive TWAP", "E2":"Alpha-AC", "E3":"Stopping", "E4":"Discrete DP",
          "E5":"Forecast MPC", "E6":"Rollout", "E7":"Maker/Taker", "E8":"PPO"}


def label(method, variant):
    if method == "E1" and variant.startswith("g"):
        gamma, b = variant[1:].split("_b")
        return f"E1 TWAP ({gamma}, {b})"
    suffix = "" if variant == "main" else " "+variant
    return f"{method} {METHOD[method]}{suffix}"


def main_grid(plt, pool, symbol, split, fill):
    selected = pool[(pool.symbol==symbol) & (pool["fill"]==fill)]
    cells = {(r.method_id, r.variant, r.source_kind, r.comparison): r for r in selected.itertuples()}
    rows = sorted({key[:2] for key in cells})
    fig, ax = plt.subplots(figsize=(16, .98*len(rows)+1.1), layout="constrained")
    ax.set(xlim=(-1.85, 9), ylim=(len(rows), -.72))
    ax.axis("off")
    ax.text(-1.8, -.38, f"{symbol}   {fill}", weight="bold", fontsize=13)
    for j, source in enumerate(("oracle", "ridge", "mlp")):
        x = j*3+1.5
        ax.text(x, -.38, source.upper(), ha="center", weight="bold", fontsize=13)
        for i, (method, variant) in enumerate(rows):
            if not j:
                ax.text(-1.8, i+.5, label(method, variant), va="center", fontsize=10)
            key = method, variant, source
            base = cells[(*key, "absolute")]
            e0 = cells[(*key, "e0")]
            color = "#d8f2e8" if e0.saving_bps_low>0 else "#fce4dd" if e0.saving_bps_high<0 else "#f1f4f7"
            ax.add_patch(plt.Rectangle((x-1.48, i+.02), 2.96, .96, color=color))
            for y, comparison in ((.22,"e0"),(.49,"e1")):
                item = cells.get((*key, comparison))
                text = "E1 reference" if item is None else (
                    f"{comparison.upper()} {item.saving_bps:+.4f}  [{item.saving_bps_low:+.4f}, {item.saving_bps_high:+.4f}]")
                ax.text(x, i+y, text, ha="center", va="center", fontsize=10, color="#173c50")
            ax.text(x, i+.77, f"CVaR {base.cvar95_bps:.3f}   Done {base.completion_rate:.3%}   Left {base.unfilled:,.1f}",
                    ha="center", va="center", fontsize=8.5, color="#425463")
    fig.suptitle(f"{split}  |  mean savings (bp) and 95% paired day intervals", weight="bold")
    return fig


def im_heatmaps(plt, decisions, registry):
    ids = {r["method_id"]: r["strategy_id"] for r in registry["strategies"] if r["symbol"]=="IM"
           and r["source"]=="ridge" and r["signal_mode"]=="normal"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for ax, (method, field, title) in zip(axes, (("E3","advantage_p50","Median wait minus attempt (ticks)"),
            ("E3","attempt_rate","Attempt frequency"), ("E4","mean_action","Mean action (lots)"))):
        frame = decisions[(decisions.strategy_id==ids[method]) & (decisions["fill"]=="queue")].copy()
        frame["mean_action"] = sum(i*frame[f"action_{i}"] for i in range(6))/frame.decisions
        grid = frame.pivot(index="remaining", columns="slot", values=field).reindex(
            index=range(1,6), columns=range(14)).to_numpy(dtype=float)
        if field=="advantage_p50":
            bound = max(abs(np.nan_to_num(grid)).max(), 1e-12)
            plot = ax.imshow(grid, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
        else:
            plot = ax.imshow(grid, cmap="YlGnBu", vmin=0, vmax=1 if method=="E3" else 5, aspect="auto")
        fig.colorbar(plot, ax=ax, pad=.02)
        ax.set(title=f"IM Ridge  |  {method}  {title}", ylabel="Remaining", xlabel="Control slot",
               xticks=range(14), yticks=range(5), yticklabels=range(1,6))
    return fig


def etf_paths(plt, root, days, registry):
    import gzip
    import json
    ids = {r["strategy_id"]:r["variant"] if r["method_id"]=="E5" else "rollout"
           for r in registry["strategies"] if r["symbol"]=="ETF" and r["source"]=="ridge"
           and r["method_id"] in ("E5","E6") and r["signal_mode"]=="normal"}
    for day in days:
        path = root/"daily"/"execution_validation"/"ETF"/day/"batch_0001"/"traces.jsonl.gz"
        points = defaultdict(dict)
        with gzip.open(path, "rt", encoding="utf8") as traces:
            for line in traces:
                row = json.loads(line)
                if row["strategy_id"] in ids and row["fill"]=="queue":
                    for w in row["windows"]:
                        if "x" in w:
                            key = row["parent_id"], w["ts"], w["filled"]
                            points[key][ids[row["strategy_id"]]] = w
        for key, plans in sorted(points.items()):
            if len(plans) != 3:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
            for name, style in (("full","o-"), ("short","s--"), ("rollout","x:")):
                w = plans[name]
                axes[0].plot(w["delta"], w["p"], style, label=name)
                axes[1].plot(w["delta"], np.cumsum(w["x"])*1e6+key[2], style, label=name)
            for ax,title in zip(axes, ("Signed cumulative drift (ticks)", "Planned cumulative quantity")):
                ax.set(xlabel="Seconds after decision", title=title)
                ax.legend()
                ax.grid(alpha=.2)
            fig.suptitle(f"ETF  |  Ridge queue  |  {key[0]}  |  slot {w['slot']}")
            return fig, path, key
    raise ValueError("no ETF Ridge representative with simultaneous plans")


def contribution(plt, frame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), layout="constrained")
    for ax, symbol in zip(axes, ("IM","ETF")):
        rows = frame[(frame.symbol==symbol) & (frame["fill"]=="queue") &
                     frame.source_kind.isin(("ridge","mlp"))]
        averages = rows.groupby(["method_id","variant","source_kind"])[
            ["e0_minus_zero_bps","zero_minus_signal_bps","saving_bps"]].mean()
        pos = np.arange(len(averages))
        ax.barh(pos-.17, averages.e0_minus_zero_bps, .33, label="E0 - Zero", color="#25697e")
        ax.barh(pos+.17, averages.zero_minus_signal_bps, .33, label="Zero - Signal", color="#dc864d")
        ax.scatter(averages.saving_bps, pos, marker="D", s=15, color="#1d262e", label="Total", zorder=3)
        ax.axvline(0, color="#36474e", lw=.8)
        ax.set(title=symbol+"  |  queue", yticks=pos,
               yticklabels=[f"{label(m,v)} {s}" for m,v,s in averages.index], xlabel="Mean savings (bp)")
        ax.invert_yaxis()
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=3)
    return fig


def training_plot(plt, root, registry):
    rows, paths = [], []
    for fit in registry["fits"].values():
        if fit["method_id"]=="E8":
            path = root/fit["folder"]/"training.json"
            epochs = read(path)["epochs"]
            if [e["epoch"] for e in epochs] != list(range(1,11)):
                raise ValueError("incomplete E8 training")
            rows.extend(dict(e, symbol=fit["symbol"], source=fit["source"]) for e in epochs)
            paths.append(path)
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for i, symbol in enumerate(("IM","ETF")):
        for j, (field, title) in enumerate((("reward_bps","Training savings (bp)"),
                ("entropy","Policy entropy"), ("completion_rate","Completion rate"))):
            ax = axes[i,j]
            for source, group in frame[frame.symbol==symbol].groupby("source"):
                curve = group.groupby("epoch")[field].mean()
                ax.plot(curve.index, curve.values, label=source, marker=".", lw=1.5)
            ax.set(xlabel="Epoch", title=symbol+"  |  "+title)
            ax.grid(alpha=.2)
            if j==0:
                ax.legend(fontsize=8)
    return fig, paths, int(frame.parents.sum())


def seed_plot(plt, summary):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for i, symbol in enumerate(("IM","ETF")):
        d = summary[(summary.symbol==symbol) & (summary.method_id=="E8") & (summary.source_kind=="mlp")
                    & (summary.signal_mode=="normal") & (summary["fill"]=="queue")]
        for ax, field in zip(axes[i], ("mean_is_bps","cvar95_bps","completion_rate")):
            matrix = d.pivot(index="predictor_seed",columns="policy_seed",values=field).to_numpy()
            ax.imshow(matrix, cmap="Blues", alpha=.6)
            for a,b in np.ndindex(matrix.shape):
                ax.text(b,a,f"{matrix[a,b]:.5f}", ha="center", va="center", fontsize=9)
            ax.set(title=f"{symbol}  |  {field}", xlabel="Policy seed", ylabel="Predictor seed",
                   xticks=range(3), yticks=range(3))
    return fig


def report(root: Path, folder: Path):
    """Build the historical review in the supplied delivery stage, without publishing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest, registry = read(root/"manifest.json"), read(root/"registry.json")
    if manifest["smoke"] or len(registry["strategies"]) != 195 or len(registry["fits"]) != 60:
        raise ValueError("report requires formal matrix")
    (folder/"figures").mkdir(parents=True, exist_ok=True)
    analysis = root/"analysis"
    figures, code = [], sha(Path(__file__))
    text = [f"# 第八轮执行研究 · {root.name}", "",
            "## 预测器与训练核对", "",
            "本轮沿用 2025 年上半年六期限标准化 MSE 选出的配置。2025 年下半年曾参与旧参数研究，"
            "2026 年也已多次查看。两段成绩均为历史研究，无法作为独立样本外证据。", "",
            "|品种|预测器|输入|λ|验证 MSE|历史训练行数|α 或最佳轮次|",
            "|---|---|---|---:|---:|---:|---|",
            "|IM|Ridge|E5 · 25 维|0|0.765876743|675,257|6752.57|",
            "|IM|MLP|E5 · 25 维|0|0.762053482|675,257|10 / 8 / 13|",
            "|ETF|Ridge|E6 · 65 维|0|0.828457358|538,738|5387.38|",
            "|ETF|MLP|E6 · 65 维|0.6|0.822938927|538,738|10 / 11 / 12|", "",
            "上表为 plan8 §3.2 的历史选参记录。价格模型的训练截至 2024 年末。各列先做分位数正态变换，"
            "再施加深度权重。六个期限分别还原为 ticks。MLP 使用 64、32 两个 ReLU 隐层，AdamW 学习率 0.001，"
            "批量 2,048，连续五轮无改善停止。本轮冻结预处理与预测权重。Oracle 包含未来信息，仅用于诊断。", "",
            "|执行拟合|拟合任务|训练规则|", "|---|---:|---|"]
    for method, rule in (("E3","IM 等待与尝试一手，分槽拟合 Ridge"),
                         ("E4","IM 枚举余量内的新增手数，分槽拟合 Ridge"),
                         ("E7","分别估计 MAKE、WAIT 相对 TAKE 的条件成本"),
                         ("E8","两层 64 单元 Tanh，PPO 固定第 10 遍，3 个策略种子")):
        n = sum(s["method_id"]==method for s in registry["fits"].values())
        text.append(f"|{method} {METHOD[method]}|{n}|{rule}|")
    text += ["", "执行拟合只使用 2025 年三季度的 queue 环境。价值回归的 α 为 1，"
             "E0、E1、E2、E5 和 E6 无执行侧训练。历史 E3 指预测输入组，单列在 history.csv。", ""]

    def figure(fig, metric, title, sources, filters):
        rel = f"figures/report8_{metric}_{root.name}.png"
        fig.savefig(folder/rel, dpi=145, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        figures.append(dict(path=rel, sha256=sha(folder/rel), filters=filters, code_sha256=code,
                            sources=[dict(path=str(p.relative_to(root)), sha256=sha(p)) for p in sources]))
        text.extend([f"![{title}]({rel})", ""])

    text += ["## 均值节省、尾部和完成质量", "",
             "表格每格依次列出相对 E0 及同预测 E1 的平均节省和 95% 区间。节省为对照 IS 减候选 IS，"
             "单位 bp。绿色表示对 E0 的区间下界大于零，橙色表示上界小于零。"
             "IM 的 E1 对照为 Ridge 的 (16,1)、MLP 和 Oracle 的 (8,1)，ETF 为 (4,2)。"
             "ETF 的 (5,2.7) 完成质量对照另见 comparisons.csv 的 e1_quality。", "",
             "日级配对重采样 2,000 次，种子 0，父单等权。每次先在每个策略内重算 P95 和不低于 P95 的平均成本 CVaR95，"
             "再平均种子。MLP 先在每个预测种子内平均策略种子，再平均三个预测种子。Done 为完成率，Left 为累计未成交手数或份数的种子均值。"
             "两种撮合单独计算，种子和撮合不增加独立样本数。", ""]
    row_count, totals, diagnostics = 0, {}, {}
    for split, name in PERIODS.items():
        src = analysis/split
        pool = pd.read_csv(src/"seed_summary.csv")
        pool = pool[(pool.level=="pooled") & (pool.signal_mode=="normal") & ~pool.historical
                    & pool.source_kind.isin(("ridge","mlp","oracle"))]
        totals[split] = pool
        summary = pd.read_csv(src/"summary.csv")
        diagnostics[split] = summary.merge(pd.read_csv(src/"diagnostics_summary.csv"),
            on=["strategy_id","fill","method_id"], how="outer", validate="one_to_one", suffixes=("", "_diag"))
        if len(summary)!=390 or len(diagnostics[split])!=390 or diagnostics[split].max_residual.isna().any():
            raise ValueError("incomplete report tables")
        row_count += int(summary.parents.sum())
        text += [f"### {name}", ""]
        for symbol in ("IM","ETF"):
            for fill in ("queue","cross"):
                figure(main_grid(plt,pool,symbol,split,fill), f"{symbol}_{split}_{fill}",
                       f"{symbol} {name} {fill}", [src/"seed_summary.csv"],
                       dict(symbol=symbol,fill=fill,signal_mode="normal",level="pooled",historical=False))
    text += ["## 通过资格与历史延续", "",
             "每个策略逐一检验均值下降、CVaR95 不增、完成率不降及累计未成交量不增。"
             "成本容差为 1e−10 bp。真实模型需同时通过 E0 和 E1。延续要求两期、全部种子和两种撮合均通过，"
             "均值区间支持单列，所有多策略比较均属探索。", "",
             "|时期|品种|真实模型组合数|通过 E0|同时通过 E0 与 E1|", "|---|---|---:|---:|---:|"]
    family = ["symbol","method_id","variant","source_kind"]
    for split, name in PERIODS.items():
        table = pd.read_csv(analysis/split/"qualification.csv")
        real = table[table.eligible_signal].groupby(family)[["pass_e0","upgrade"]].all()
        for symbol in ("IM","ETF"):
            group = real.loc[symbol]
            text.append(f"|{name}|{symbol}|{len(group)}|{group.pass_e0.sum()}|{group.upgrade.sum()}|")
    winners = table[table.historical_continuity][family].drop_duplicates()
    text += ["", "达到历史延续标准的组合为 " + "、".join(
        f"{sym} {label(mid,v)} {kind}" for sym,mid,v,kind in winners.itertuples(index=False,name=None))+"。"
        if len(winners) else "没有组合达到历史延续标准。", "",
        "## 方法对照", "", "下表为 queue 下逐项配对的节省及日级区间，单位 bp。", "",
        "|时期|比较|信号|均值节省|95% 区间|CVaR95 节省|", "|---|---|---|---:|---|---:|"]
    for split, name in PERIODS.items():
        pool = totals[split]
        for key, desc in (("e3","IM E4 对 E3"),("short","ETF Full 对 Short"),("rollout","ETF Full 对 Rollout")):
            for r in pool[(pool["fill"]=="queue") & (pool.comparison==key)].itertuples():
                text.append(f"|{name}|{desc}|{r.source_kind}|{r.saving_bps:+.5f}|"
                            f"[{r.saving_bps_low:+.5f}, {r.saving_bps_high:+.5f}]|{r.cvar95_saving_bps:+.5f}|")
    val = analysis/"execution_validation"
    text += ["", "### IM 等待边界与手数", "",
             "开发验证期 Ridge、queue 按剩余手数和实际窗口汇总。上图的等待成本减尝试成本大于零时，"
             "在两动作都有估值的条件下选择尝试一手。下两图为 E3 尝试比例和 E4 平均新增手数。空白表示无观测。", ""]
    figure(im_heatmaps(plt,pd.read_csv(val/"im_decisions.csv"),registry), "im_actions", "IM 停止与数量",
           [val/"im_decisions.csv",root/"registry.json"], dict(fill="queue",source="ridge",methods=["E3","E4"]))
    fig,path,key = etf_paths(plt,root,manifest["dates"]["execution_validation"]["ETF"],registry)
    text += ["### ETF 同一父单的首步规划", "",
             f"父单 `{key[0]}`，时点 {key[1]} ns，已成交 {key[2]:,} 份。"
             "图中为同一当前信息下的计划，后续实际目标会随成交与信号重算。", ""]
    figure(fig,"etf_plans","ETF 预测与计划",[path,root/"registry.json"],
           dict(fill="queue",source="ridge",parent_id=key[0],ts=key[1],filled=key[2]))
    text += ["## 信号贡献", "",
             "每笔父单把 E0 减真实策略的 IS 分为基础进度或同权零信号的贡献、信号数值的贡献。"
             "只对均值使用该恒等式。独立无预测重训另列在 comparisons.csv 的 blind 行。"
             "Oracle 保留率只在同方法对 E0 的 Oracle 节省区间下界为正且分母超过成本容差时给出，"
             "否则保留绝对差，见 seed_summary.csv。", ""]
    for split, name in PERIODS.items():
        src = analysis/split/"attribution.csv"
        text += [f"### {name}", ""]
        figure(contribution(plt,pd.read_csv(src)),f"contribution_{split}",name+"均值归因",[src],
               dict(fill="queue",source_kind=["ridge","mlp"]))
    text += ["## E7 撮合敏感性", "", "列出相对 E0 和全 MAKE 的均值节省，单位 bp。"
             "同一模型在两种撮合下符号相反时视为撮合敏感。双撮合均合格也无法证明真实排队已经还原。", "",
             "|时期|品种|信号|queue 对 E0|cross 对 E0|queue 对 MAKE|cross 对 MAKE|", "|---|---|---|---:|---:|---:|---:|"]
    for split, name in PERIODS.items():
        d = totals[split]
        for (sym,kind),group in d[d.method_id=="E7"].groupby(["symbol","source_kind"]):
            values = group.set_index(["comparison","fill"]).saving_bps
            numbers = [values[c,f] for c in ("e0","make") for f in ("queue","cross")]
            text.append(f"|{name}|{sym}|{kind}|"+"|".join(f"{v:+.5f}" for v in numbers)+"|")
    text += ["", "路由次数、撤单量与完成指标均按策略种子等权平均。maker 占比取有成交父单的均值，"
             "5 秒方向化 markout 仅取有有效观测的 maker 成交父单，缺失时标为 —。", "",
             "|时期|品种|信号|撮合|TAKE / MAKE / WAIT|maker 占比|markout bp|撤单量|完成率|",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for split, name in PERIODS.items():
        d = diagnostics[split]
        route = d[(d.method_id=="E7") & (d.signal_mode=="normal") & (d.source!="none")]
        for (sym, kind, fill), g in route.groupby(["symbol","source_kind","fill"]):
            counts = " / ".join(f"{g['route_'+r].mean():,.1f}" for r in ("TAKE","MAKE","WAIT"))
            maker, markout = g.maker_share.mean(), g.maker_markout5_bps.mean()
            share = f"{maker:.2%}" if pd.notna(maker) else "—"
            change = f"{markout:+.4f}" if pd.notna(markout) else "—"
            text.append(f"|{name}|{sym}|{kind}|{fill}|{counts}|{share}|{change}|"
                        f"{g.cancel_qty.mean():,.1f}|{g.completion_rate.mean():.3%}|")
    text += ["", "## E8 训练与种子", "",
             "下图按预测来源平均三个 PPO 种子，回报为 E0 相对训练策略的 IS 节省，训练期曲线只用于核查。"
             "Adam 学习率 3e−4，裁剪范围 0.2，每批 256 个完整父单，四轮更新，熵系数 0.01。", ""]
    fig,paths,episodes = training_plot(plt,root,registry)
    figure(fig,"ppo_training","PPO 逐轮训练",[root/"registry.json",*paths],dict(method="E8",aggregate="policy_seed_mean"))
    for split, name in PERIODS.items():
        text += [f"### {name} MLP × PPO", ""]
        src = analysis/split/"summary.csv"
        figure(seed_plot(plt,pd.read_csv(src)),f"ppo_seeds_{split}","E8 九组种子",[src],
               dict(source_kind="mlp",signal_mode="normal",fill="queue",method="E8"))
    text += ["### E8 动作分布", "",
             "按 queue 的有效策略决策计算各动作比例，再取种子均值。IM 动作 0 至 5 为新增手数。"
             "ETF 动作 0 至 5 分别对应 0、0.5、1、1.5、2、3 个标准片，动作 6 为 TWAP 欠量。", "",
             "|时期|品种|信号|0|1|2|3|4|5|6|", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, name in PERIODS.items():
        d = diagnostics[split]
        policy = d[(d.method_id=="E8") & (d.signal_mode=="normal") & (d["fill"]=="queue")]
        for (sym, kind), g in policy.groupby(["symbol","source_kind"]):
            counts = g[[f"action_{i}" for i in range(7)]]
            shares = counts.div(counts.sum(axis=1), axis=0).mean()
            values = [f"{v:.2%}" if pd.notna(v) else "—" for v in shares]
            if sym=="IM":
                values[-1] = "—"
            text.append(f"|{name}|{sym}|{kind}|"+"|".join(values)+"|")
    text += ["", "## 运行核对与复现", "",
             f"冻结引用 {len(registry['predictors'])} 个价格模型，新增训练 0 个。执行侧共拟合 {len(registry['fits'])} 个任务，"
             f"PPO 消费 {episodes:,} 个父单回合。正式策略 {len(registry['strategies'])} 个，两期两种撮合共 {row_count:,} 条策略父单记录。"
             "下表取各方法所有策略及撮合中最慢的逐策略分位数，单位 μs。", "",
             "|时期|方法|读取 P95|决策 P95|求解 P50|求解 P95|求解 P99|最大投影残差|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split, name in PERIODS.items():
        for method, group in diagnostics[split].groupby("method_id"):
            timings = group[["read_p95_us","decision_p95_us","solve_p50_us","solve_p95_us","solve_p99_us"]].max()
            text.append(f"|{name}|{method}|"+"|".join(f"{v:.2f}" if pd.notna(v) else "—" for v in timings)
                        +f"|{group.max_residual.max():.2g}|")
    text += ["", "价格模型来自 `development/predict/runs/shared/decoupled_20261205_03/models_frozen.json`。"
             "运行目录的 registry.json 列出模型、执行权重和策略身份，analysis 下两期的 qualification.csv、comparisons.csv "
             "逐项列出未通过的原因，diagnostics_summary.csv 保留信号覆盖、动作及求解诊断。"
             "尚未验证独立未见时期的表现、真实市场冲击和实盘排队。", "",
             "在项目根目录执行以下命令，使用两个未占用的运行编号。原运行保持只读。", "",
             "```sh", "# 在项目根目录执行",
             "python -B -m development.execution.experiments.plan8.run smoke 试跑编号",
             "python -B -m development.execution.experiments.plan8.run formal 新编号 --smoke 试跑编号",
             "```", ""]
    (folder/"report8.md").write_text("\n".join(text), encoding="utf8")
    return dict(report="report8.md", figures=figures, sha256=sha(folder/"report8.md"))
