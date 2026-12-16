"""Plan9 §5. Pair replay rows before computing statistics or admitting windows."""
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from development.execution.common.plan8_registry import read, sha
from development.execution.experiments.plan8.analysis import TOL, bootstrap, bootstrap_days

VALIDATION, REVIEW = "execution_validation", "historical_test"
FILLS = ("queue", "cross")
ORDINARY = tuple(f"P{i}" for i in range(7))
WINDOWS = tuple(f"D{i}" for i in range(1, 7))
GROUP = ["symbol", "method_id", "variant", "source_kind"]
IDENTITY = [*GROUP, "strategy_id", "window", "source", "signal_mode", "predictor_seed",
            "policy_seed", "fit_id"]
PUBLIC = ["parent_id","symbol","day","contract","nominal_ns","start_ns","deadline_ns","side","quantity"]
KEYS = [*PUBLIC, "strategy_id","fill","split","run_id"]
MEANS = ["is_net_bps","finish_seconds","maker_share","maker_markout5_bps","sweep_share","pre_tail_remaining"]
HASHES = ["order_hash","fill_hash","behavior_hash"]
PARENT_COLS = [*KEYS, *MEANS, *HASHES, "is_bps","unfilled","filled","completed","cancel_qty"]
DIAGNOSTIC_COLS = ["eligible","covered","optimized","changed","wait","fallback","unsupported",
                   "masked_actions","route_TAKE","route_MAKE","route_WAIT","blocked","switches",
                   "duplicate_targets","trade_probability_sum","positive_actions","positive_qty",
                   "max_wait_streak","attempts","attempt_fills","goals","goals_reached"]
METRICS = ["mean_is_bps","p95_bps","cvar95_bps","completion_rate","unfilled","day_mean_bps"]
DELTAS = ["saving_bps","p95_saving_bps","cvar95_saving_bps","completion_gain",
          "unfilled_reduction","day_saving_bps"]
SIGN = np.array([1.,1.,1.,-1.,1.,1.])


def route(spec):
    return spec["method_id"] in ("E7", "PPO-08", "PPO-12")


def public_days(root, symbol, days):
    public = {}
    for day in days:
        records = read(root/"parents"/symbol/day/"parents.json")["parents"]
        if not records or any(r["day"] != day or r["symbol"] != symbol for r in records):
            raise ValueError(f"invalid public parent partition: {symbol}/{day}")
        keys = {tuple(r[k] for k in PUBLIC[1:]) for r in records}
        if len(keys)!=len(records) or len({r["parent_id"] for r in records})!=len(records):
            raise ValueError(f"duplicate public parent: {symbol}/{day}")
        public[day] = pa.Table.from_pylist([{k:r[k] for k in PUBLIC} for r in records])
    if len(public)!=len(days):
        raise ValueError("duplicate date")
    return public


def align(table, parents, sids, run_id, split):
    """Restore strategy × fill × common-parent order. Never intersect key sets."""
    def locate(key, choices):
        column = table[key]
        result = pc.index_in(column, value_set=choices)
        if result.null_count:
            raise ValueError(f"extra or wrong {key}")
        return result.to_numpy()

    parent = locate("parent_id", parents["parent_id"])
    fill = locate("fill", pa.array(FILLS))
    strategy = locate("strategy_id", pa.array(sids))
    index = (2*strategy+fill)*len(parents)+parent
    counts = np.bincount(index, minlength=2*len(sids)*len(parents))
    if len(table)!=len(counts) or not (counts==1).all():
        raise ValueError(f"missing={sum(counts==0)}, duplicate={sum(counts>1)}")
    for key, expected in (("run_id",run_id), ("split",split)):
        if table[key].null_count or not pc.all(pc.equal(table[key], expected)).as_py():
            raise ValueError(f"unexpected {key}")
    linear = np.arange(len(index), dtype=np.int32)
    if not np.array_equal(index, linear):
        inverse = np.empty_like(index)
        inverse[index] = linear
        table = table.take(inverse)
    positions = linear % len(parents)
    for key in PUBLIC[1:]:
        actual = table[key]
        if actual.null_count or not pc.all(pc.equal(actual, pc.take(parents[key], positions))).as_py():
            raise ValueError(f"parent mismatch: {key}")
    return table


def reduce_day(table,ordinary_ioc,day):
    """Validate aligned outcomes before releasing fills, diagnostics and traces."""
    shape = len(ordinary_ioc), 2
    totals = defaultdict(lambda: np.zeros(shape))
    def values(key):
        return table[key].to_numpy().reshape(*shape,-1)

    u = values("unfilled")
    if not ((u>=0).all() and (u<=values("quantity")).all() and
            np.array_equal(u,values("quantity")-values("filled")) and
            np.array_equal(u==0,values("completed")) and np.isfinite(values("is_bps")).all()):
        raise ValueError(f"invalid economic outcome {day}")
    for key in [*HASHES,"is_bps","is_net_bps","unfilled"]:
        if table[key].null_count:
            raise ValueError(f"missing {key}")
        a = values(key)[ordinary_ioc]
        if not np.array_equal(a[:,0],a[:,1]):
            raise ValueError(f"IOC mismatch {day} {key}")
    for key in MEANS:
        v = np.asarray(values(key),dtype=float)
        totals[key] += np.nansum(v,axis=2)
        totals[key+"_n"] += np.isfinite(v).sum(axis=2)
    totals["cancel_qty"] += values("cancel_qty").sum(axis=2)
    for key in DIAGNOSTIC_COLS:
        if table[key].null_count:
            raise ValueError(f"missing diagnostic {key}")
        v = values(key)
        if key=="optimized":
            totals["switch_pairs"] += np.maximum(0,v.astype(np.int64)-1).sum(axis=2)
        if key=="max_wait_streak":
            totals["streak_sum"] += v.sum(axis=2)
            np.maximum(totals[key],v.max(axis=2),out=totals[key])
        else:
            totals[key] += v.sum(axis=2)
    if np.any(u>np.iinfo(np.int32).max):
        raise ValueError("unfilled does not fit compact record")
    return values("is_bps"),u.astype(np.int32),dict(totals)


def merge_stats(totals,stats):
    for key,value in stats.items():
        if key=="max_wait_streak":
            np.maximum(totals[key],value,out=totals[key])
        else:
            totals[key]+=value


def replay_batches(root, split, symbol, public, specs):
    """Storage reconstructs the shared columns. Consume at most one replay batch at a time."""
    from .storage import iter_tables
    by_batch = defaultdict(list)
    for sid, spec in specs.items():
        by_batch[spec["batch"]].append(sid)
    if read(root/"manifest.json").get("retention")=="summary":
        from .compact import batches
        yield from batches(root,split,symbol,public,by_batch)
        return
    tables = iter_tables(root,split,symbol,table="parents",columns=PARENT_COLS+DIAGNOSTIC_COLS)
    n = sum(map(len, public.values()))
    seen = set()
    for _ in by_batch:
        # A batch includes exactly one restored table per trading day.
        for j in range(len(public)):
            table = next(tables, None)
            if table is None:
                raise ValueError("missing replay partition")
            day = table["day"][0].as_py()
            if j == 0:
                sid = table["strategy_id"][0].as_py()
                if sid not in specs:
                    raise ValueError(f"unregistered strategy {sid}")
                batch = specs[sid]["batch"]
                if batch in seen:
                    raise ValueError(f"duplicate batch {batch}")
                seen.add(batch)
                sids = sorted(by_batch[batch])
                shape = len(sids), 2
                ordinary_ioc = np.array([not route(specs[s]) for s in sids])
                cost = np.empty((*shape,n), dtype=np.float64)
                left = np.empty((*shape,n), dtype=np.int32)
                totals = defaultdict(lambda: np.zeros(shape))
                cursor = 0
                offsets = {}
                for date, common in public.items():
                    offsets[date] = slice(cursor, cursor+len(common))
                    cursor += len(common)
            if day not in offsets:
                raise ValueError(f"extra or duplicate day {day}")
            sl = offsets.pop(day)
            table = align(table, public[day], sids, root.name, split)

            x,u,stats = reduce_day(table,ordinary_ioc,day)
            cost[:,:,sl] = x
            left[:,:,sl] = u
            merge_stats(totals,stats)
        yield sids, cost, left, totals
    if next(tables,None) is not None:
        raise ValueError("extra replay partition")


def summarize(x, left, day, counts):
    """Recheck tails with order statistics independently of interpolated quantiles."""
    p50, p95 = np.quantile(x, [.5,.95])
    tail = x[x>=p95]
    n, complete = len(x), left==0
    total = int(left.sum())
    result = dict(parents=n,mean_is_bps=float(x.mean()),p50_bps=p50,p95_bps=p95,
                  cvar95_bps=tail.mean(),tail_n=len(tail),incomplete=n-int(complete.sum()),
                  completion_rate=complete.mean(),unfilled=total,
                  day_mean_bps=(np.bincount(day,x)/counts).mean())
    ordered = np.sort(x)
    k = .95*(n-1)
    lo, hi = int(k), int(np.ceil(k))
    check = ordered[lo]+(k-lo)*(ordered[hi]-ordered[lo])
    start = np.searchsorted(ordered,p95,side="left")
    if (abs(check-p95)>TOL or abs(ordered.mean()-result["mean_is_bps"])>TOL or
            abs(ordered[start:].mean()-result["cvar95_bps"])>TOL or len(tail)!=n-start or
            np.count_nonzero(left)!=result["incomplete"] or int(np.bincount(day,left).sum())!=total):
        raise ArithmeticError("independent parent statistics disagree")
    return result


def outcomes(root, split, symbol, days, specs, folder):
    public = public_days(root,symbol,days)
    counts = np.array([len(p) for p in public.values()])
    day = np.repeat(np.arange(len(days)),counts)
    weights = bootstrap_days(len(days))
    np.savez_compressed(folder/f"bootstrap_{symbol}.npz", days=np.array(days), counts=weights,seed=0)
    rows = []
    # One stored bootstrap array for IOC, two only for actual routing strategies.
    replicas = np.empty((sum(1+route(s) for s in specs.values()),len(weights),len(METRICS)))
    rep = -1
    for sids,cost,left,totals in replay_batches(root,split,symbol,public,specs):
        for i,sid in enumerate(sids):
            spec = specs[sid]
            for j,fill in enumerate(FILLS):
                x, u = cost[i,j], left[i,j]
                if not j or route(spec):
                    rep += 1
                    replicas[rep] = bootstrap(x,u==0,u,day,weights)
                row = {k:spec[k] for k in IDENTITY}
                row.update(split=split,fill=fill,rep=rep,**summarize(x,u,day,counts))
                for key,value in totals.items():
                    if key in MEANS:
                        denom = totals[key+"_n"][i,j]
                        row[key] = value[i,j]/denom if denom else None
                    elif key=="trade_probability_sum":
                        row[key] = float(value[i,j])
                    else:
                        row[key] = int(value[i,j])
                for method,metric,numerator,denominator in (
                        ("PPO-02","attempt_fill_rate","attempt_fills","attempts"),
                        ("PPO-03","trade_probability","trade_probability_sum","optimized"),
                        ("PPO-03","conditional_qty","positive_qty","positive_actions"),
                        ("PPO-03","mean_max_wait_streak","streak_sum","parents"),
                        ("PPO-04","switch_rate","switches","switch_pairs"),
                        ("PPO-12","goal_completion_rate","goals_reached","goals")):
                    if spec["method_id"]==method:
                        row[metric] = row[numerator]/row[denominator] if row[denominator] else None
                rows.append(row)
    if rep+1 != len(replicas):
        raise ValueError("missing bootstrap identity")
    return rows, replicas


def controls(row, index):
    """Method contrasts hold source, window and applicable seeds fixed."""
    method, variant, mode = row["method_id"], row["variant"], row["signal_mode"]
    source, window, policy = row["source"], row["window"], row["policy_seed"]
    refs = {}
    def add(name, m=method, v=variant, s=source, w=window, p=policy, kind=mode):
        key = m,v,s,w,p,kind,row["fill"]
        if key not in index and (row["split"]==VALIDATION or w in (None,"D1","D6")):
            raise ValueError(f"missing control {name} for {key}")
        refs[name] = index.get(key)
    if window and window!="D1":
        add("d1",w="D1")
    if mode!="normal" or source=="none":
        return refs
    if window:
        add("zero",kind="zero")
        add("blind",s="blind",kind="blind")
    elif source!="oracle":
        add("zero",s="zero",kind="zero")
    if row["source_kind"] in ORDINARY[1:]:
        add("p0",s="P0")
    if method=="E4":
        add("e3",m="E3")
    if method=="E5" and variant=="full":
        add("short",v="short")
        add("rollout",m="E6",v="main")
    if method in ("PPO-08","E7"):
        add("make",m="E7",v="make",s="none",w=None,p=None)
    if not method.startswith("PPO"):
        return refs
    if method!="PPO-00":
        add("ppo00_matched",m="PPO-00",v="matched")
    if method in ("PPO-02","PPO-03","PPO-12") or (method=="PPO-00" and variant=="matched"):
        add("ppo00",m="PPO-00",v="main")
    if method=="PPO-02":
        add("e3",m="E3",p=None)
    if method in ("PPO-04","PPO-05"):
        variants = ("g16_b1","g8_b1") if row["symbol"]=="IM" else ("g4_b2","g5_b2.7","g5.5_b2.7")
        for v in variants:
            add("e1_"+v,m="E1",v=v,w=None,p=None)
    if method=="PPO-05":
        for m in ("E2","E6"):
            add(m.lower(),m=m,w=None,p=None)
    if method in ("PPO-05","PPO-06") and row["symbol"]=="ETF":
        for v in ("full","short"):
            add("e5_"+v,m="E5",v=v,w=None,p=None)
    if method=="PPO-06":
        add("ppo01",m="PPO-01")
    if method=="PPO-07":
        add("ppo03",m="PPO-03")
    if method=="PPO-08":
        add("e7",m="E7",p=None)
    if method=="PPO-12":
        add("ppo08",m="PPO-08")
    return refs


def qualify(row, e0):
    fail = []
    if e0["mean_is_bps"]-row["mean_is_bps"]<=TOL:
        fail.append("mean_is")
    if row["cvar95_bps"]>e0["cvar95_bps"]+TOL:
        fail.append("cvar95")
    if row["incomplete"]>e0["incomplete"]:
        fail.append("completion")
    if row["unfilled"]>e0["unfilled"]:
        fail.append("unfilled")
    row.update(passed=not fail, failures=",".join(fail),
               quality_regression=bool(fail) and "mean_is" not in fail)


def bounds(samples, fields):
    lo, hi = np.quantile(samples,[.025,.975],axis=0)
    return {name+key:v for key,x in (("_low",lo),("_high",hi)) for name,v in zip(fields,x)}


def compare(rows, replicas):
    """Compute each actual strategy's tails before equal weighting nested seed groups."""
    index = {(r["method_id"],r["variant"],r["source"],r["window"],r["policy_seed"],
              r["signal_mode"],r["fill"]): i for i,r in enumerate(rows)}
    if len(index)!=len(rows):
        raise ValueError("duplicate analysis identity")
    e0 = {r["fill"]:i for i,r in enumerate(rows) if r["method_id"]=="E0"}
    metrics = np.array([[r[k] for k in METRICS] for r in rows])
    slots = np.array([r.pop("rep") for r in rows])
    groups, paired, pooled = defaultdict(list), [], []
    group_fields = [*GROUP,"window","signal_mode","fill","split"]
    for i,r in enumerate(rows):
        ref = e0[r["fill"]]
        delta = (metrics[ref]-metrics[i])*SIGN
        r.update(zip(DELTAS,delta))
        qualify(r,rows[ref])
        if r["method_id"]=="E0":
            r["failures"] = "baseline"
        key = tuple(r[k] for k in group_fields)
        groups[key,"absolute"].append((i,None))
        groups[key,"e0"].append((i,ref))
        for name,j in controls(r,index).items():
            if j is None:
                paired.append(dict(strategy_id=r["strategy_id"],fill=r["fill"],
                                   comparison=name,unavailable="control_not_in_review_lock"))
            else:
                groups[key,name].append((i,j))
    for (key,name),members in groups.items():
        current = np.array([i for i,_ in members])
        fields = METRICS if name=="absolute" else DELTAS
        if name=="absolute":
            values = metrics[current]
            draws = replicas[slots[current]]
        else:
            ref = np.array([j for _,j in members])
            values = (metrics[ref]-metrics[current])*SIGN
            draws = (replicas[slots[ref]]-replicas[slots[current]])*SIGN
        if name!="absolute":
            lo,hi = np.quantile(draws,[.025,.975],axis=1)
            for t,(i,j) in enumerate(members):
                item = rows[i] if name=="e0" else dict(strategy_id=rows[i]["strategy_id"],
                    fill=rows[i]["fill"],comparison=name,control_id=rows[j]["strategy_id"],
                    **dict(zip(DELTAS,values[t])))
                item.update({k+suffix:v for suffix,a in (("_low",lo),("_high",hi))
                             for k,v in zip(fields,a[t])})
                item["interval_support"] = bool(lo[t,0]>0)
                if name!="e0":
                    paired.append(item)
        # Predictor groups have identical complete policy-seed sets.
        partitions = defaultdict(list)
        for j,i in enumerate(current):
            partitions[rows[i]["predictor_seed"]].append(j)
        policy_sets = {frozenset(rows[current[j]]["policy_seed"] for j in ix) for ix in partitions.values()}
        if len(policy_sets)!=1:
            raise ValueError(f"incomplete seed pairing for {key}")
        predictor_means, policy_sd = [], []
        for predictor,ix in partitions.items():
            predictor_means.append(values[ix].mean(axis=0))
            if len(ix)>1:
                policy_sd.append(values[ix].std(axis=0,ddof=1))
        point = np.mean(predictor_means,axis=0)
        result = dict(zip(group_fields,key))
        result.update(comparison=name,n=len(current),**dict(zip(fields,point)),
                      **bounds(draws.mean(axis=0),fields))
        if policy_sd:
            result.update(zip((f+"_policy_sd" for f in fields),np.mean(policy_sd,axis=0)))
        if len(partitions)>1:
            result.update(zip((f+"_predictor_sd" for f in fields),np.std(predictor_means,axis=0,ddof=1)))
        if name!="absolute":
            result["interval_support"] = result["saving_bps_low"]>0
        if name=="e0":
            result["all_pass"] = all(rows[i]["passed"] for i in current)
        pooled.append(result)
    return pd.DataFrame(rows),pd.DataFrame(paired),pd.DataFrame(pooled)


def normal(df):
    return df[df.source_kind.isin(ORDINARY) & (df.signal_mode=="normal")]


def select_windows(summary):
    """One eligible winning window per method/variant and ordinary prediction route."""
    if set(summary.split)!={VALIDATION}:
        raise ValueError("selection accepts validation only")
    entries = []
    eligible = normal(summary[summary.window.notna()])
    for key, group in eligible.groupby(GROUP):
        symbol,method,variant,source = key
        p_seeds = [None] if source=="P0" else range(3)
        a_seeds = range(3) if method.startswith("PPO") else [None]
        expected = {(w,f,p,a) for w in WINDOWS for f in FILLS for p in p_seeds for a in a_seeds}
        def seed(x):
            return None if pd.isna(x) else int(x)
        observed = {(r.window,r.fill,seed(r.predictor_seed),seed(r.policy_seed))
                    for r in group.itertuples()}
        if len(group)!=len(expected) or expected!=observed:
            raise ValueError(f"missing/duplicate validation seeds: {key}")
        trials = []
        for w in WINDOWS:
            window = group[group.window==w]
            score = {}
            for fill in FILLS:
                x = window.loc[window["fill"]==fill,"saving_bps"]
                score[fill] = fsum(x)/len(x)
            trials.append(dict(zip(GROUP,key),window=w,queue=score["queue"],cross=score["cross"],
                               worst_saving_bps=min(score.values()),all_pass=bool(window.passed.all()),
                               failed=int((~window.passed).sum())))
        # A stable sort retains the shorter window on exact ties.
        trials.sort(key=lambda t:(not t["all_pass"],-t["worst_saving_bps"]))
        best = trials[0] if trials[0]["all_pass"] else None
        for rank,t in enumerate(trials,1):
            t["rank"] = rank if t["all_pass"] else None
            t.update(selected=t is best,selected_window=best["window"] if best else "none",
                     reason="selected" if t is best else "quality_or_mean_failed" if not t["all_pass"]
                     else "lower_score_or_tie")
        entries.extend(trials)
    return pd.DataFrame(entries)


def review_ids(specs, selection):
    chosen = {(r.symbol,r.method_id,r.variant,r.source_kind,r.window)
              for r in selection.itertuples() if r.selected}
    blind = {(sym,m,v,w) for sym,m,v,_,w in chosen}
    retained = []
    for s in specs:
        key = s["symbol"],s["method_id"],s["variant"]
        window = s["window"]
        if (window in (None,"D1","D6") or (*key,s["source_kind"],window) in chosen
                or (s["signal_mode"]=="blind" and (*key,window) in blind)):
            retained.append(s["strategy_id"])
    return sorted(set(retained))


def stability(summary, previous):
    """No ranking is performed here. Require all seeds and fills in both periods."""
    keys = ["strategy_id","fill"]
    if previous.duplicated(keys).any() or summary.duplicated(keys).any():
        raise ValueError("duplicate validation or review parent strategy")
    if set(previous.split)!={VALIDATION} or set(summary.split)!={REVIEW}:
        raise ValueError("incorrect split for stability")
    validation = previous.set_index(keys).passed
    summary["validation_passed"] = validation.loc[pd.MultiIndex.from_frame(summary[keys])].to_numpy()
    summary["both_periods"] = summary.passed & summary.validation_passed
    all_pass = summary.groupby([*GROUP,"signal_mode","window"],dropna=False).both_periods.transform("all")
    summary["stable"] = all_pass & summary.source_kind.isin(ORDINARY) & (summary.signal_mode=="normal")


def training_tables(root, registry, folder):
    params, curves = [], []
    for fit_id, spec in registry["fits"].items():
        result = read(root/spec["folder"]/"training.json")
        row = {k:spec[k] for k in (*GROUP,"fit_id","source","window","policy_seed","predictor_seed")}
        for k in ("parents","updates","fitted","pooled","unsupported","fallback_estimated","fallback_observed"):
            row[k] = result.get(k)
        if spec["method_id"].startswith("PPO"):
            epochs = result["epochs"]
            stages = ("low","high") if spec["method_id"]=="PPO-12" else ("main",)
            if ([(e["stage"],e["epoch"]) for e in epochs]!=[(s,i) for s in stages for i in range(1,11)]
                    or sum(e["updates"] for e in epochs)!=result["updates"]):
                raise ValueError(f"training update mismatch: {fit_id}")
            for e in epochs:
                values = {k:v for k,v in e.items() if not isinstance(v,(list,dict))}
                curves.append(dict(values,fit_id=fit_id))
        params.append(row)
    fits = pd.DataFrame(params)
    fits.to_parquet(folder/"fits.parquet",compression="zstd",index=False)
    pd.DataFrame(curves).to_parquet(folder/"training.parquet",compression="zstd",index=False)
    return fits


def analyze(root: Path, split: str, folder: Path):
    """Read previously verified partitions. Publication and locking belong to the runner."""
    folder.mkdir(parents=True,exist_ok=True)
    registry = read(root/"registry.json")
    specs = registry["strategies"]
    dates = read(root/"manifest.json")["dates"][split]
    val = root/"analysis"/VALIDATION
    if split==REVIEW:
        retained = read(root/"review.lock.json")["review_ids"]
        if retained!=review_ids(specs,pd.read_csv(val/"selection.csv")):
            raise ValueError("review lock differs from validation selection")
        locked = set(retained)
        specs = [s for s in specs if s["strategy_id"] in locked]
        fits = pd.read_parquet(val/"fits.parquet")
    elif split==VALIDATION:
        fits = training_tables(root,registry,folder)
    else:
        raise ValueError("only validation or locked historical test allowed")
    if len({s["strategy_id"] for s in specs})!=len(specs) or set(dates)!={s["symbol"] for s in specs}:
        raise ValueError("unexpected registry")
    tables = defaultdict(list)
    for symbol, days in dates.items():
        subset = {s["strategy_id"]:s for s in specs if s["symbol"]==symbol}
        rows, replicas = outcomes(root,split,symbol,days,subset,folder)
        summary, paired, seeds = compare(rows,replicas)
        tables["qualification"].append(summary)
        tables["comparisons"].append(paired)
        tables["seed_summary"].append(seeds)
        del rows, replicas
    result = {}
    primary = pd.concat(tables["qualification"],ignore_index=True)
    if len(primary)!=2*len(specs):
        raise ValueError("strategy fill count")
    primary["updates"] = primary.fit_id.map(fits.set_index("fit_id").updates)
    if split==VALIDATION:
        selection = select_windows(primary)
        selection.to_csv(folder/"selection.csv",index=False)
        retained = review_ids(specs,selection)
        result.update(selections="selection.csv",selected=int(selection.selected.sum()),
                      training="training.parquet",fits="fits.parquet")
    else:
        previous = pd.read_parquet(val/"qualification.parquet",columns=["strategy_id","fill","split","passed"])
        stability(primary,previous)
        result["stable_families"] = len(primary[primary.stable].drop_duplicates([*GROUP,"window"]))
    result.update(rows=int(primary.parents.sum()),review_ids=retained,
                  comparisons="comparisons.parquet",qualification="qualification.parquet",
                  seed_summary="seed_summary.parquet",regressions=int(primary.quality_regression.sum()))
    primary.to_parquet(folder/result["qualification"],compression="zstd",index=False)
    for name in ("comparisons","seed_summary"):
        pd.concat(tables[name],ignore_index=True).to_parquet(folder/result[name],compression="zstd",index=False)
    return result


def report(root: Path, folder: Path):
    from .analysis_report import report as render
    return render(root,folder)
