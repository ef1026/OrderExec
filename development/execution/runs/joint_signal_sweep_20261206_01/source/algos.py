"""执行算法。

一个算法只回答一件事：此刻（收到这条 tick、手上没有挂单）该发什么子单。
它只能看到 State：父单、已成交量、当前及过去的 tick。撮合、延迟、撤单由 evaluate.py 负责。

写新算法：继承 Algo，实现 decide()，用 @register 注册，然后
    python evaluate.py --algos twap bestlimit my_algo:param=0.3
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

REGISTRY: dict[str, type] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def make(spec: str) -> "Algo":
    """'bestlimit' 或 'bestlimit:interval=15,ttl=15'。"""
    name, _, text = spec.partition(":")
    if name not in REGISTRY:
        raise SystemExit(f"unknown algo {name!r}; have {sorted(REGISTRY)}")
    params = {}
    for item in filter(None, text.split(",")):
        key, _, value = item.partition("=")
        params[key] = float(value)
    algo = REGISTRY[name](**params)
    algo.spec = spec
    return algo


class Child(NamedTuple):
    """一张子单：quantity 为数量，limit 为限价；tif 为 'IOC'（不成即撤）或 'GTC'（挂单等待）。"""
    quantity: int
    limit: float
    tif: str
    reason: str


class Algo:
    name = "base"

    def __init__(self, interval: float = 10.0, ttl: float = 5.0, urgent: float = 0.2):
        if interval <= 0 or ttl <= 0 or not 0 < urgent <= 1:
            raise ValueError("need interval > 0, ttl > 0, 0 < urgent <= 1")
        self.interval_ns = int(interval * 1e9)   # 切片长度
        self.ttl_ns = int(ttl * 1e9)             # 挂单最长停留，到时撤单重挂
        self.urgent = urgent                     # 窗口最后这一比例的时间强制吃单

    def prepare(self, ticks, inst) -> None:
        """每个交易日的每个时段调用一次，用于批量算预测。只许算因果特征：某条 tick 的值只能用它和更早的 tick。"""

    def reset(self, order) -> None:
        """每个父单开始时调用；在这里清掉状态。"""

    def observe(self, state) -> None:
        """每条 tick 都调用（包括有挂单时），用于维护滚动特征。"""

    def decide(self, state) -> Child | None:
        """没有挂单时每条 tick 调用一次；返回 None 表示不动作。"""
        raise NotImplementedError

    # ---- 常用部件 -------------------------------------------------------------------
    def urgent_start(self, order) -> int:
        return order.deadline - int((order.deadline - order.start) * self.urgent)

    def is_urgent(self, state) -> bool:
        return state.tick.ts >= self.urgent_start(state.order)

    def slice_due(self, state) -> int:
        """按时间进度，到当前切片为止应累计完成的数量减去已成交量。"""
        o = state.order
        n = max(1, math.ceil((o.deadline - o.start) / self.interval_ns))
        k = min(n, (state.tick.ts - o.start) // self.interval_ns + 1)
        target = min(o.quantity, math.ceil(o.quantity * k / n / o.lot) * o.lot)
        return max(0, target - state.filled)

    def sweep(self, state) -> Child | None:
        """收尾：剩余全部以对手最深一档为限价 IOC。"""
        opp = state.opposite
        return Child(state.remaining, opp[-1][0], "IOC", "deadline_sweep") if opp else None


@register
class Twap(Algo):
    """现用 TWAP（configs/live/im26_guard.toml）：窗口等分，每片以对手一档 IOC 吃单，没成交的并入下一片。"""
    name = "twap"

    def __init__(self, interval=5.0, ttl=5.0, urgent=0.2):
        super().__init__(interval, ttl, urgent)

    def decide(self, state):
        if not state.opposite:
            return None
        if self.is_urgent(state):
            return self.sweep(state)
        return Child(self.slice_due(state), state.opposite[0][0], "IOC", "twap")


@register
class BestLimit(Algo):
    """现用 BestLimit（live5m/im5m_default.toml）：切片数量挂在本方一档，ttl 秒未成交撤单重挂；最后 20% 时间吃单收尾。"""
    name = "bestlimit"

    def __init__(self, interval=15.0, ttl=15.0, urgent=0.2):
        super().__init__(interval, ttl, urgent)

    def decide(self, state):
        if not state.opposite:
            return None
        if self.is_urgent(state):
            return self.sweep(state)
        if not state.same:
            return None
        return Child(self.slice_due(state), state.same[0][0], "GTC", "bestlimit")


@register
class Ridge(BestLimit):
    """BestLimit 加一个短期预测（特征和下单规则取自线上并行对照的 ridge_15s）。本该挂单时，若预测中间价朝不利方向走
    （≥ 阈值）且价差不宽，改为 IOC 吃对手一档的 1/take；3 秒内最多吃一次。

    IM、ETF 各一个模型，切分见 evaluate.SPLITS：训练集拟合，验证集选 horizon / 阈值 / spread / take。
    重训：python algos.py --seed 0，写入 data/ridge_im_etf.joblib，验证集全部候选见其中的 grid。
    """
    name = "ridge"
    LOOKBACKS = (5, 15, 30, 60)
    STALE = {"IM": 2, "ETF": 4}          # 找 h 秒前的行情时最多旧几秒（ETF 快照 3 秒一条）
    MODEL = Path(__file__).resolve().parent / "data" / "ridge_im_etf.joblib"
    _art, _cache = None, {}

    def __init__(self, interval=15.0, ttl=15.0, urgent=0.2, horizon=0.0, quantile=0.0, spread=0.0, take=0.0):
        super().__init__(interval, ttl, urgent)
        if Ridge._art is None:
            import joblib
            Ridge._art = joblib.load(self.MODEL)
        self.given = dict(horizon=int(horizon), quantile=round(quantile), spread=int(spread), take=int(take))  # 0 = 用选定值
        self.forecasts, self.last_cross = {}, None

    @classmethod
    def features(cls, ticks, inst):
        """(时间, 中间价（跳）, 特征矩阵, 该行特征是否齐全)；每一行只用这条和更早的 tick。"""
        traded = np.cumsum([t.volume for t in ticks]) / inst.lot      # 数量都换成手
        keep = [i for i, t in enumerate(ticks) if t.mid is not None]
        if not keep:
            return None
        ts = np.array([ticks[i].ts for i in keep], dtype=np.int64)
        bid, bq = np.array([ticks[i].bids[0] for i in keep], float).T
        ask, aq = np.array([ticks[i].asks[0] for i in keep], float).T
        bq, aq, traded = bq / inst.lot, aq / inst.lot, traded[keep]
        mid, spread, imb = (bid + ask) / (2 * inst.tick), (ask - bid) / inst.tick, (bq - aq) / (bq + aq)
        lb, la = np.log1p(bq), np.log1p(aq)
        cols, fresh = [spread, imb, spread * imb / 2, lb, la], np.ones(len(ts), bool)
        for h in cls.LOOKBACKS:
            p, ok = cls.at(ts, ts - h * 10**9, cls.STALE[inst.symbol])
            fresh &= ok
            cols += [lb - lb[p], la - la[p], imb - imb[p], mid - mid[p], np.log1p(traded - traded[p])]
        return ts, mid, np.column_stack(cols), fresh

    @staticmethod
    def at(ts, when, stale):
        i = np.searchsorted(ts, when, side="right") - 1
        p = np.maximum(i, 0)
        return p, (i >= 0) & (when - ts[p] <= stale * 10**9)

    def prepare(self, ticks, inst):
        art = self._art[inst.symbol]
        g = {k: v or art["chosen"][k] for k, v in self.given.items()}
        self.threshold = art["thresholds"][g["horizon"], g["quantile"]]
        self.spread, self.take = g["spread"], g["take"]
        if not ticks:
            return
        key = (inst.symbol, ticks[0].ts, g["horizon"])
        if key not in Ridge._cache:
            if len(Ridge._cache) >= 12:
                Ridge._cache.clear()
            f = self.features(ticks, inst)
            out = {}
            if f is not None and f[3].any():
                out = dict(zip(f[0][f[3]].tolist(), art["models"][g["horizon"]].predict(f[2][f[3]]).tolist()))
            Ridge._cache[key] = out
        self.forecasts.update(Ridge._cache[key])

    def reset(self, order):
        self.last_cross = None

    def decide(self, state):
        child = super().decide(state)
        if child is None or child.tif != "GTC":
            return child
        t, o = state.tick, state.order
        forecast = self.forecasts.get(t.ts)
        if (forecast is None or o.sign * forecast < self.threshold
                or t.asks[0][0] - t.bids[0][0] > self.spread * o.tick + 1e-9
                or (self.last_cross is not None and t.ts - self.last_cross < 3_000_000_000)):
            return child
        price, size = state.opposite[0]
        q = min(child.quantity, size // self.take) // o.lot * o.lot
        if not q:
            return child
        self.last_cross = t.ts
        return Child(q, price, "IOC", "forecast_ioc")


# ==== Ridge 训练 ==========================================================================
GRID = dict(horizon=(15, 5, 30), quantile=(35, 60, 85), spread=(1, 3, 5), take=(4, 1))     # 并列取靠前的
PER_DAY = 2000


def ridge_samples(job):
    """一天的训练样本：随机抽 PER_DAY 条，目标为未来 [h/2, h] 秒内 4 个等距时刻的平均中间价变动（跳）。"""
    import evaluate as E
    symbol, day, seed, per_day = job
    inst, rng = E.INSTRUMENTS[symbol], np.random.default_rng([seed, day.toordinal()])
    xs, ys = [], []
    for ticks in E.load_day(symbol, day)[1]:
        f = Ridge.features(ticks, inst) if ticks else None
        if f is None or not f[3].any():
            continue
        ts, mid, x, fresh = f
        rows = np.flatnonzero(fresh)
        rows = np.sort(rng.choice(rows, min(len(rows), per_day // 2), replace=False))
        y = []
        for h in GRID["horizon"]:
            p, ok = Ridge.at(ts, ts[rows, None] + (np.linspace(h / 2, h, 4) * 1e9).astype(np.int64), Ridge.STALE[symbol])
            ok &= ts[rows, None] + int(h * 1e9) <= ts[-1]
            y.append(np.where(ok.all(1), mid[p].mean(1) - mid[rows], np.nan))
        xs.append(x[rows])
        ys.append(np.column_stack(y))
    return (np.concatenate(xs), np.concatenate(ys)) if xs else None


def fit_ridge(seed: int, workers: int = 64):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    from multiprocessing import get_context
    import joblib
    import polars as pl
    from sklearn.linear_model import Ridge as Linear
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    import evaluate as E
    ctx = get_context("spawn")      # 训练后主进程已有计算线程，fork 出的子进程会死锁
    art = {}
    for symbol in E.INSTRUMENTS:
        days = {k: E.available_days(symbol, *E.SPLITS[k]) for k in ("train", "valid")}
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            got = {k: [r for r in pool.map(ridge_samples, [(symbol, d, seed, PER_DAY) for d in v], chunksize=4) if r] for k, v in days.items()}
        x, y = (np.concatenate([g[i] for g in got["train"]]) for i in (0, 1))
        xv, yv = (np.concatenate([g[i] for g in got["valid"]]) for i in (0, 1))
        a = art[symbol] = dict(models={}, thresholds={}, ic={}, seed=seed, days={k: (str(v[0]), str(v[-1]), len(v)) for k, v in days.items()},
                               rows=dict(train=len(x), valid=len(xv)), chosen=None, clip={})
        for k, h in enumerate(GRID["horizon"]):
            ok = np.isfinite(y[:, k])
            c = a["clip"][h] = float(np.quantile(np.abs(y[ok, k]), 0.99))            # 训练集 99% 分位截尾
            m = a["models"][h] = make_pipeline(QuantileTransformer(n_quantiles=256, output_distribution="normal", random_state=seed),
                                               Linear(alpha=20)).fit(x[ok], np.clip(y[ok, k], -c, c))
            pred, ov = m.predict(xv), np.isfinite(yv[:, k])
            a["ic"][h] = float(np.corrcoef(pred[ov], yv[ov, k])[0, 1])
            for q in GRID["quantile"]:
                a["thresholds"][h, q] = float(np.quantile(np.abs(pred), q / 100))     # 阈值取验证集 |预测| 的分位
    joblib.dump(art, Ridge.MODEL)
    specs = {s: g for s, g in ((f"ridge:horizon={h},quantile={q},spread={p},take={t}", dict(horizon=h, quantile=q, spread=p, take=t))
                               for h, q, p, t in product(*GRID.values()))}
    for symbol in E.INSTRUMENTS:
        total = {}
        for fill in ("queue", "cross"):
            cfg = dict(minutes=[2.0], algos=["bestlimit", *specs], stride=None, skip_open=5, instrument={}, sim=dict(latency_ms=500, cancel_ms=500, fill=fill))
            with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
                rows = [r for rs, _ in pool.map(E.run_day, [(symbol, d, cfg) for d in E.available_days(symbol, *E.SPLITS["valid"])], chunksize=1) for r in rs]
            f = pl.DataFrame(rows, infer_schema_length=None).group_by("algo").agg(pl.col("is_bps").mean(), pl.col("forecast_share").mean())
            for algo, v, share in f.iter_rows():
                total.setdefault(algo, {})[fill] = (v, share)
        score = {k: (v["queue"][0] + v["cross"][0]) / 2 for k, v in total.items()}
        best = min(specs, key=lambda k: score[k])
        art[symbol]["chosen"] = specs[best]
        art[symbol]["grid"] = {k: dict(queue=v["queue"][0], cross=v["cross"][0], share=v["queue"][1]) for k, v in total.items()}
        print(symbol, "样本", art[symbol]["rows"], "验证 IC", art[symbol]["ic"], "\n  bestlimit 验证 IS", total["bestlimit"],
              "\n  选定", best, total[best], "\n  线上原设置", total["ridge:horizon=15,quantile=35,spread=1,take=4"], flush=True)
    joblib.dump(art, Ridge.MODEL)


if __name__ == "__main__":
    import argparse
    import algos
    cli = argparse.ArgumentParser(description="训练 Ridge")
    cli.add_argument("--seed", type=int, default=0)
    algos.fit_ridge(cli.parse_args().seed)
