"""读数据 → 预处理 → 逐 tick 撮合回放 → 执行评价指标。

    python evaluate.py --symbols IM ETF --minutes 1 2 5 10 --algos twap bestlimit ridge
    python viz.py

每个 (品种, 交易日, 窗口, 方向, 算法) 是一个父单，所有算法面对同一批父单，互不影响。
撮合流程取自 ChaoticTraderLive 的 ExecutionSession + SimBroker，但挂单按自己的挂单价成交（实盘模拟器按对手价）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import polars as pl

import algos as A

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
SEC = 1_000_000_000
# Ridge 的切分：训练集拟合，验证集选参，测试集只看一次。TWAP、BestLimit 没有要拟合的东西
SPLITS = {"train": (date(2022, 7, 22), date(2024, 12, 31)), "valid": (date(2025, 1, 1), date(2025, 12, 31)),
          "test": (date(2026, 1, 1), date(2026, 11, 30))}


# ==== 品种 ==============================================================================
@dataclass(frozen=True)
class Instrument:
    symbol: str
    tick: float          # 最小变动价位
    lot: int             # 最小下单单位
    multiplier: float    # 合约乘数
    quantity: int        # 默认父单数量
    max_child: int       # 单张子单上限
    fee_bps: float       # 手续费（成交额的 bp）；单列，不进 is_bps
    sessions: tuple      # 连续竞价时段
    max_gap: float       # 到达行情最多比窗口起点晚多少秒


INSTRUMENTS = {
    "IM": Instrument("IM", 0.2, 1, 200, 5, 5, 0.23, (("09:30", "11:30"), ("13:00", "15:00")), 5),
    # ETF 手续费 0.5bp 是假设；14:57 后为收盘集合竞价
    "ETF": Instrument("ETF", 0.001, 100, 1, 1_000_000, 1_000_000, 0.5, (("09:30", "11:30"), ("13:00", "14:57")), 10),
}


@dataclass(frozen=True)
class Sim:
    """latency/cancel：报单、撤单延迟。fill：挂单怎样算成交。
    queue = 同价成交量先扣掉挂单时前方排队量，再轮到自己（偏乐观）；
    cross = 只有对手价打到挂单价才成交（偏悲观）。
    挂单成交一律按自己的挂单价。"""
    latency_ms: float = 500
    cancel_ms: float = 500
    fill: str = "queue"


# ==== 数据与预处理 =======================================================================
class Tick:
    __slots__ = ("ts", "bids", "asks", "last", "volume", "turnover", "mid")

    def __init__(self, ts, bids, asks, last, volume, turnover):
        self.ts, self.bids, self.asks, self.last = ts, bids, asks, last
        self.volume, self.turnover = volume, turnover          # 相对上一条快照的增量
        self.mid = (bids[0][0] + asks[0][0]) / 2 if bids and asks else None

    @property
    def imbalance(self):
        if self.mid is None:
            return None
        b, a = self.bids[0][1], self.asks[0][1]
        return (b - a) / (b + a)


def available_days(symbol: str, start: date | None = None, end: date | None = None) -> list[date]:
    days = sorted(date.fromisoformat(p.stem) for p in (DATA / symbol).glob("*.parquet"))
    return [d for d in days if (start is None or d >= start) and (end is None or d <= end)]


def hhmm(text: str) -> int:
    h, m = text.split(":")
    return (int(h) * 60 + int(m)) * 60


def load_day(symbol: str, day: date) -> tuple[str, list[list[Tick]]]:
    """(合约, 每个连续竞价时段的 tick 列表)。

    同一时间戳保留最后一条；累计成交量额转为增量，回退置 0；无量/无价的档位去掉；
    买一高于卖一时两边清空（保留该 tick，视为无行情）；单边盘口保留（流动性枯竭不能被过滤掉）。
    """
    inst = INSTRUMENTS[symbol]
    f = (pl.read_parquet(DATA / os.environ.get("ORDEREXEC_SHFE", symbol) / f"{day}.parquet").sort("datetime", "seq")
         .unique("datetime", keep="last", maintain_order=True)
         .with_columns(pl.col("volume").diff().fill_null(0).clip(0).alias("dv"),
                       pl.col("turnover").diff().fill_null(0).clip(0).alias("dt"),
                       pl.col("datetime").dt.epoch("ns").alias("ts")))
    base = int((datetime(day.year, day.month, day.day) - datetime(1970, 1, 1)).total_seconds()) * SEC
    levels = [n for n in range(1, 6) if f[f"a{n}"].max() > 0 or f[f"b{n}"].max() > 0]
    book = {s: [(f[f"{s}{n}"].to_list(), f[f"{s}{n}_v"].to_list()) for n in levels] for s in "ba"}
    ts, last, dv, dt = (f[c].to_list() for c in ("ts", "last", "dv", "dt"))

    def side(s, i):
        out = {}
        for p, v in book[s]:
            if p[i] > 0 and v[i] > 0 and math.isfinite(p[i]):
                out[p[i]] = max(out.get(p[i], 0), int(v[i]))
        return tuple(sorted(out.items(), reverse=s == "b"))

    sessions = []
    arr = np.asarray(ts)
    for lo, hi in inst.sessions:
        i0, i1 = np.searchsorted(arr, base + hhmm(lo) * SEC), np.searchsorted(arr, base + hhmm(hi) * SEC, "right")
        ticks = []
        for i in range(i0, i1):
            b, a = side("b", i), side("a", i)
            if b and a and b[0][0] > a[0][0]:
                b, a = (), ()
            ticks.append(Tick(ts[i], b, a, last[i], dv[i], dt[i]))
        sessions.append(ticks)
    return f["contract"][0], sessions


# ==== 父单 ==============================================================================
@dataclass(frozen=True)
class Order:
    symbol: str
    side: str            # BUY / SELL
    quantity: int
    start: int           # 纳秒（北京时间当作 UTC 计）
    deadline: int
    lot: int
    tick: float
    max_child: int

    @property
    def sign(self):
        return 1 if self.side == "BUY" else -1


def grid(inst: Instrument, minutes: float, stride: float, skip_open: float) -> list[list[int]]:
    """每个时段的窗口起点（当日秒）：开盘后 skip_open 分钟起，每 stride 分钟一个，窗口必须在时段内结束。"""
    out = []
    for lo, hi in inst.sessions:
        first, stop = hhmm(lo) + int(skip_open * 60), hhmm(hi) - int(minutes * 60)
        out.append(list(range(first, stop + 1, int(stride * 60))))
    return out


# ==== 撮合回放 ===========================================================================
class State:
    """算法能看到的全部信息。"""
    __slots__ = ("order", "filled", "tick")

    def __init__(self, order):
        self.order, self.filled, self.tick = order, 0, None

    @property
    def remaining(self):
        return self.order.quantity - self.filled

    @property
    def opposite(self):
        return self.tick.asks if self.order.side == "BUY" else self.tick.bids

    @property
    def same(self):
        return self.tick.bids if self.order.side == "BUY" else self.tick.asks


class Working:
    __slots__ = ("quantity", "limit", "tif", "reason", "sent", "active", "cancel", "ahead", "filled", "end", "status")

    def __init__(self, child, sent):
        self.quantity, self.limit, self.tif, self.reason = child
        self.sent, self.active, self.cancel, self.ahead = sent, None, None, 0
        self.filled, self.end, self.status = 0, None, "PENDING"

    @property
    def remaining(self):
        return self.quantity - self.filled


def simulate(order: Order, ticks: list[Tick], algo: A.Algo, sim: Sim):
    """逐 tick 回放一个父单，返回 (fills, children)。ticks 从到达行情开始，到 deadline 为止。

    fills: (ts, 数量, 价格, 'taker'|'maker', 当时中间价, 当时对手一档)
    """
    buy = order.side == "BUY"
    lat, clat = int(sim.latency_ms * 1e6), int(sim.cancel_ms * 1e6)
    state, fills, children = State(order), [], []
    displayed, avail = {}, {}
    work = None
    algo.reset(order)
    urgent_at = algo.urgent_start(order)

    def done(w, ts, status):
        nonlocal work
        w.end, w.status, work = ts, status, None

    def match(w, t, liquidity):
        for price, _ in (t.asks if buy else t.bids):
            if (price > w.limit + 1e-10) if buy else (price < w.limit - 1e-10):
                break
            q = min(w.remaining, avail[price]) // order.lot * order.lot
            if q:
                avail[price] -= q
                w.filled += q
                state.filled += q
                paid = w.limit if liquidity == "maker" else price
                fills.append((t.ts, q, paid, liquidity, t.mid, (t.asks if buy else t.bids)[0][0]))
            if not w.remaining:
                break

    def arrive(w, t):
        w.active, w.status = t.ts, "ACTIVE"
        match(w, t, "taker")
        if not w.remaining:
            done(w, t.ts, "FILLED")
        elif w.tif == "IOC":
            done(w, t.ts, "EXPIRED")
        else:
            same = t.bids if buy else t.asks
            w.ahead = next((q for p, q in same if abs(p - w.limit) < 1e-10), 0)

    for t in ticks:
        if t.ts > order.deadline:
            break
        # 自己吃掉的量不会凭空恢复：只有显示量再增加的部分才重新可用
        current = dict(t.asks if buy else t.bids)
        avail = {p: q if p not in displayed else max(0, min(q, avail[p] + q - displayed[p]))
                 for p, q in current.items()}
        displayed = current
        # 1) 场内挂单先撮合
        if work is not None and work.active is not None:
            w = work
            if sim.fill == "queue" and abs(t.last - w.limit) < 1e-10 and t.volume > 0:
                used = min(w.ahead, t.volume)
                w.ahead -= used
                q = int(min(w.remaining, t.volume - used)) // order.lot * order.lot
                if q:
                    w.filled += q
                    state.filled += q
                    fills.append((t.ts, q, w.limit, "maker", t.mid, None))
            match(w, t, "maker")
            if not w.remaining:
                done(w, t.ts, "FILLED")
        # 2) 撤单生效
        if work is not None and work.cancel is not None and t.ts >= work.cancel:
            done(work, t.ts, "CANCELED")
        # 3) 在途报单到达
        if work is not None and work.active is None and t.ts >= work.sent + lat:
            arrive(work, t)
        # 4) 撤单请求：到期 / 进入收尾段 / 窗口结束
        if work is not None and work.active is not None and work.cancel is None and (
                t.ts >= urgent_at or t.ts >= order.deadline or t.ts - work.active >= algo.ttl_ns):
            work.cancel = t.ts + clat
            if not clat:
                done(work, t.ts, "CANCELED")
        # 5) 新决策
        state.tick = t
        algo.observe(state)
        if work is None and state.remaining > 0 and t.ts < order.deadline:
            child = algo.decide(state)
            if child is None:
                continue
            q = min(int(child.quantity), state.remaining, order.max_child) // order.lot * order.lot
            if q <= 0:
                continue
            x = child.limit / order.tick
            limit = (math.floor(x + 1e-9) if buy else math.ceil(x - 1e-9)) * order.tick
            work = Working(child._replace(quantity=q, limit=limit), t.ts)
            children.append(work)
            if not lat:
                arrive(work, t)
    if work is not None:
        done(work, order.deadline, "DEADLINE")
    return fills, children


# ==== 单个父单的指标 =======================================================================
def measure(order: Order, inst: Instrument, window: list[Tick], after: list[Tick], fills, children) -> dict:
    """window：[到达, deadline] 的 tick；after：deadline 之后若干 tick，只用于 5 秒后的价格变动。

    成本一律正数 = 吃亏。买单付高、卖单收低都为正。
    """
    s = order.sign
    valid = [t for t in window if t.mid is not None]
    arrival, end = valid[0].mid, valid[-1]
    qty = sum(f[1] for f in fills)
    paid = sum(f[1] * f[2] for f in fills)
    left = order.quantity - qty
    cleanup = end.asks[0][0] if s > 0 else end.bids[0][0]      # 未成交部分按期末对手价补齐
    cost = s * (paid + left * cleanup - order.quantity * arrival)
    denom = order.quantity * arrival
    price_all = (paid + left * cleanup) / order.quantity
    # 市场基准：时间加权中间价、成交均价（不含到达快照对应的、到达之前的成交）
    ts = np.array([t.ts for t in valid] + [order.deadline], float)
    mids = np.array([t.mid for t in valid])
    twap = float((mids * np.diff(ts)).sum() / (order.deadline - valid[0].ts))
    vol = sum(t.volume for t in window[1:])
    turn = sum(t.turnover for t in window[1:])
    vwap = turn / vol / inst.multiplier if vol > 0 and turn > 0 else None
    bp = lambda ref: s * (price_all / ref - 1) * 1e4 if ref else None
    # 成交当刻相对中间价付出的价差（挂单成交为负）
    wm = [(f[1], f[2], f[4]) for f in fills if f[4] is not None]
    spread = sum(q * s * (p - m) for q, p, m in wm)
    mq = sum(q for q, _, _ in wm)
    # 成交 5 秒后中间价的变动：负 = 价格朝我方不利方向走（被逆向选择）
    tail = valid + [t for t in after if t.mid is not None]
    tts = np.array([t.ts for t in tail])
    mk = mkq = 0.0
    for t, q, _, _, m, _ in fills:
        i = int(np.searchsorted(tts, t + 5 * SEC))
        if m is not None and i < len(tail) and tts[i] <= t + 10 * SEC:
            mk, mkq = mk + q * s * (tail[i].mid - m) / m * 1e4, mkq + q
    rets = np.diff(np.log(mids))
    return dict(
        quantity=order.quantity, filled=qty, fill_rate=qty / order.quantity, completed=left == 0,
        arrival_mid=arrival, terminal_mid=end.mid, avg_price=paid / qty if qty else None,
        market_twap=twap, market_vwap=vwap,
        is_bps=cost / denom * 1e4, is_ticks=cost / order.quantity / inst.tick,
        is_net_bps=cost / denom * 1e4 + inst.fee_bps * price_all / arrival,
        is_cash=cost * inst.multiplier,
        vs_twap_bps=bp(twap), vs_vwap_bps=bp(vwap),
        spread_bps=spread / mq / arrival * 1e4 if mq else None,
        markout5_bps=mk / mkq if mkq else None,
        maker_share=sum(f[1] for f in fills if f[3] == "maker") / qty if qty else None,
        sweep_share=sum(c.filled for c in children if c.reason == "deadline_sweep") / order.quantity,
        forecast_share=sum(c.filled for c in children if c.reason == "forecast_ioc") / order.quantity,
        children=len(children), cancels=sum(c.cancel is not None for c in children),
        finish_seconds=(fills[-1][0] - order.start) / SEC if left == 0 else None,
        participation=qty / vol if vol > 0 else None,
        arrival_spread_ticks=(valid[0].asks[0][0] - valid[0].bids[0][0]) / inst.tick,
        window_move_bps=s * (end.mid / arrival - 1) * 1e4,
        window_vol_bps=float(np.sqrt((rets ** 2).sum()) * 1e4) if len(rets) else 0.0,
        terminal_quote_age=(order.deadline - end.ts) / SEC,
    )


# ==== 一个交易日 =========================================================================
def build(symbol, sessions, day, minutes, stride, skip_open, quantity):
    """产出 (窗口起点秒, 父单, 窗口 tick, 之后的 tick)；行情不足的窗口产出 None。"""
    inst = INSTRUMENTS[symbol]
    base = int((datetime(day.year, day.month, day.day) - datetime(1970, 1, 1)).total_seconds())
    for ticks, starts in zip(sessions, grid(inst, minutes, stride, skip_open)):
        ts = np.array([t.ts for t in ticks], dtype=np.int64)
        for sec in starts:
            t0 = (base + sec) * SEC
            t1 = t0 + int(minutes * 60 * SEC)
            i, j = np.searchsorted(ts, t0), np.searchsorted(ts, t1, "right")
            if i >= j or ts[i] - t0 > inst.max_gap * SEC or ticks[i].mid is None:
                yield sec, None, None, None
                continue
            for side in ("BUY", "SELL"):
                order = Order(symbol, side, quantity, int(ts[i]), t1, inst.lot, inst.tick, inst.max_child)
                yield sec, order, ticks[i:j], ticks[j:j + 30]


def run_day(job):
    symbol, day, cfg = job
    sim = Sim(**cfg["sim"])
    inst = replace(INSTRUMENTS[symbol], **cfg["instrument"].get(symbol, {}))
    contract, sessions = load_day(symbol, day)
    made = [A.make(spec) for spec in cfg["algos"]]
    for algo in made:
        for ticks in sessions:
            algo.prepare(ticks, inst)
    rows, skipped = [], 0
    for minutes in cfg["minutes"]:
        stride = cfg["stride"] or max(minutes, 5)
        for sec, order, window, after in build(symbol, sessions, day, minutes, stride, cfg["skip_open"], inst.quantity):
            if order is None:
                skipped += 1
                continue
            for algo in made:
                fills, children = simulate(order, window, algo, sim)
                rows.append(dict(symbol=symbol, contract=contract, day=day, minutes=float(minutes),
                                 start=f"{sec // 3600:02d}:{sec % 3600 // 60:02d}", side=order.side, algo=algo.spec,
                                 **measure(order, inst, window, after, fills, children)))
    return rows, skipped


def replay(symbol: str, day: date, start: str, side: str, spec: str, minutes: float, sim: Sim = Sim(),
           overrides: dict | None = None):
    """重放单个父单，给可视化和排查用：返回 (order, window, fills, children, metrics)。"""
    inst = replace(INSTRUMENTS[symbol], **(overrides or {}).get(symbol, {}))
    _, sessions = load_day(symbol, day)
    want = hhmm(start)
    base = int((datetime(day.year, day.month, day.day) - datetime(1970, 1, 1)).total_seconds())
    for (lo, hi), ticks in zip(inst.sessions, sessions):
        if hhmm(lo) <= want < hhmm(hi):
            t0, t1 = (base + want) * SEC, (base + want) * SEC + int(minutes * 60 * SEC)
            window = [t for t in ticks if t0 <= t.ts <= t1]
            after = [t for t in ticks if t.ts > t1][:30]
            order = Order(symbol, side, inst.quantity, window[0].ts, t1, inst.lot, inst.tick, inst.max_child)
            algo = A.make(spec)
            algo.prepare(ticks, inst)
            fills, children = simulate(order, window, algo, sim)
            return order, window, fills, children, measure(order, inst, window, after, fills, children)
    raise SystemExit(f"{start} is outside the sessions of {symbol}")


# ==== 汇总 ==============================================================================
MEANS = ("fill_rate", "is_bps", "is_ticks", "is_net_bps", "vs_twap_bps", "vs_vwap_bps", "spread_bps", "markout5_bps",
         "maker_share", "sweep_share", "forecast_share", "children", "cancels", "finish_seconds", "participation")


def cluster_t(frame: pl.DataFrame, column: str) -> float | None:
    """按交易日聚合后的 t 值（同一天的窗口相互相关，不能当独立样本）。"""
    x = frame.group_by("day").agg(pl.col(column).mean())[column].drop_nulls().to_numpy()
    sd = x.std(ddof=1) if len(x) > 1 else 0
    return float(x.mean() / sd * math.sqrt(len(x))) if sd > 0 else None


def split_of() -> pl.Expr:
    e = pl.lit("after")
    for k, (a, b) in SPLITS.items():
        e = pl.when(pl.col("day").is_between(a, b)).then(pl.lit(k)).otherwise(e)
    return e


def summarize(parents: pl.DataFrame, baseline: str) -> pl.DataFrame:
    """每个 (品种, 窗口, 算法) 的总体结果，以及按年、时段、方向、波动分组的结果；配对差 = 算法 − baseline（负 = 更省）。"""
    keys = ["symbol", "minutes", "day", "start", "side"]
    base = parents.filter(pl.col("algo") == baseline).select(*keys, pl.col("is_bps").alias("base_is"))
    vol_cut = (parents.group_by("symbol", "minutes").agg(pl.col("window_vol_bps").median().alias("cut")))
    f = (parents.join(base, on=keys, how="left").join(vol_cut, on=["symbol", "minutes"])
         .with_columns((pl.col("is_bps") - pl.col("base_is")).alias("diff"),
                       pl.lit("all").alias("g_all"), split_of().alias("g_split"), pl.col("day").dt.year().cast(pl.String).alias("g_year"),
                       pl.col("start").str.slice(0, 2).alias("g_hour"), pl.col("side").alias("g_side"),
                       pl.when(pl.col("window_vol_bps") > pl.col("cut")).then(pl.lit("high")).otherwise(pl.lit("low")).alias("g_vol")))
    out = []
    for g in ("all", "split", "year", "hour", "side", "vol"):
        for (symbol, minutes, value, algo), x in f.group_by("symbol", "minutes", f"g_{g}", "algo", maintain_order=True):
            q95 = x["is_bps"].quantile(0.95)
            row = dict(symbol=symbol, minutes=minutes, group=g, value=value, algo=algo, parents=x.height,
                       days=x["day"].n_unique(), completed=x["completed"].mean(),
                       **{m: x[m].mean() for m in MEANS}, is_median_bps=x["is_bps"].median(), is_std_bps=x["is_bps"].std(),
                       vs_twap_std_bps=x["vs_twap_bps"].std(),
                       is_p95_bps=q95, is_cvar95_bps=x.filter(pl.col("is_bps") >= q95)["is_bps"].mean(),
                       is_t_day=cluster_t(x, "is_bps"))
            if algo != baseline:
                row |= dict(diff_bps=x["diff"].mean(), diff_t_day=cluster_t(x, "diff"),
                            win_rate=x.filter(pl.col("diff") != 0).select((pl.col("diff") < 0).mean()).item())
            out.append(row)
    return pl.DataFrame(out, infer_schema_length=None).sort("group", "symbol", "minutes", "value", "algo")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=["IM", "ETF"], choices=sorted(INSTRUMENTS))
    p.add_argument("--minutes", nargs="+", type=float, default=[2.0], help="执行窗口（分钟），可多个")
    p.add_argument("--algos", nargs="+", default=["twap", "bestlimit", "ridge"], help="第一个是配对比较的基准；可带参数 name:k=v,k=v")
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--stride", type=float, help="相邻窗口起点间隔（分钟），默认 max(窗口, 5)")
    p.add_argument("--skip-open", type=float, default=5, help="每个时段开头跳过的分钟数")
    p.add_argument("--quantity", nargs="*", default=[], help="父单数量，如 IM=8 ETF=500000")
    p.add_argument("--latency-ms", type=float, default=500)
    p.add_argument("--cancel-ms", type=float, default=500)
    p.add_argument("--fill", choices=("queue", "cross"), default="queue", help="挂单怎样算成交：排队 / 穿价")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    p.add_argument("--tag", help="结果目录名，默认与 --fill 相同")
    args = p.parse_args()
    args.tag = args.tag or args.fill
    over = {k: {"quantity": int(v)} for k, v in (x.split("=") for x in args.quantity)}
    cfg = dict(minutes=args.minutes, algos=args.algos, stride=args.stride, skip_open=args.skip_open, instrument=over,
               sim=asdict(Sim(args.latency_ms, args.cancel_ms, args.fill)))
    jobs = [(s, d, cfg) for s in args.symbols for d in available_days(s, args.start, args.end)]
    rows, skipped = [], 0
    with ProcessPoolExecutor(args.workers) as pool:
        for k, (r, n) in enumerate(pool.map(run_day, jobs, chunksize=2), 1):
            rows += r
            skipped += n
            if k % 200 == 0:
                print(f"{k}/{len(jobs)} days", flush=True)
    parents = pl.DataFrame(rows, infer_schema_length=None)
    out = RESULTS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    parents.write_parquet(out / "parents.parquet")
    table = summarize(parents, args.algos[0])
    table.write_csv(out / "summary.csv")
    cfg |= dict(symbols=args.symbols, start=str(args.start), end=str(args.end), skipped_windows=skipped,
                days={s: sum(j[0] == s for j in jobs) for s in args.symbols},
                instruments={s: asdict(replace(INSTRUMENTS[s], **over.get(s, {}))) for s in args.symbols})
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    with pl.Config(tbl_rows=60, tbl_cols=20, float_precision=3, tbl_width_chars=220):
        print(table.filter(pl.col("group") == "all").select(
            "symbol", "minutes", "algo", "parents", "completed", "is_bps", "is_ticks", "is_std_bps", "is_p95_bps",
            "vs_twap_bps", "vs_vwap_bps", "maker_share", "sweep_share", "markout5_bps", "diff_bps", "diff_t_day", "win_rate"))
    print(f"skipped windows (no usable arrival quote): {skipped}\n→ {out}")


if __name__ == "__main__":
    main()
