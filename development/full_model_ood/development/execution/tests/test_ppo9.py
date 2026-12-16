"""Plan9 integration tests on synthetic snapshots. No historical predictions or results."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import evaluate as E
from development.execution.common import ppo9 as api
from development.execution.common.plan8_registry import SETTINGS
from development.execution.common.replay import replay_case
from development.execution.signal_rl import fit as vanilla
from development.execution.signal_twap.executor import ScheduledIOC
from development.execution.ppo_factorized.executor import likelihood as quantity_likelihood
from development.execution.ppo_continuous.executor import likelihood as beta_likelihood
from development.execution.ppo_constrained.executor import penalty
from development.execution.ppo_cvar.executor import penalties
from development.execution.forecast_mpc.executor import Executor as MPC


class Provider:
    def __init__(self, symbol, source="P1_s0", zero=False, ready=True):
        self.h = api.HORIZONS[symbol]
        self.source, self.blind = source, source == "blind"
        self.zero, self.ready = zero or self.blind, ready

    def get(self, t, h, deadline):
        if not self.ready or t+h*E.SEC > deadline:
            return 0., "no_signal", -1
        return (0., "zero", -1) if self.zero else ((h - 4.)/10, "model", -1)

    def vector(self, t, deadline):
        v = [self.get(t, h, deadline) for h in self.h]
        return tuple(x[0] for x in v), tuple(x[1] != "no_signal" for x in v), v[0][1]


def cases(symbol):
    i = E.INSTRUMENTS[symbol]
    duration = SETTINGS[symbol]["duration"]
    dt = E.SEC // 2 if symbol == "IM" else 3*E.SEC
    window = []
    for j in range(duration*E.SEC//dt+1):
        price = 100. + (j//4)*i.tick
        window.append(E.Tick(j*dt, ((price,i.quantity),), ((price+i.tick,i.quantity),), price, 0, 0.))
    result = []
    for side in ("BUY", "SELL"):
        o = E.Order(symbol, side, i.quantity, 0, duration*E.SEC, i.lot, i.tick, i.max_child)
        result.append((side, o, window, []))
    return result


def force(artifact, action):
    artifact["actor.weight"].fill(0.)
    artifact["actor.bias"].fill(0.)
    artifact["actor.bias"][action] = 9.


def dummy(method, symbol, provider):
    spec = api.contract(method, symbol)
    width = 9 if provider.blind else 21
    prep = dict(source=provider.source, mean=[0.]*width, scale=[1.]*width)
    if method == 12:
        weights = dict(low=vanilla._network(width+2, spec["outputs"]).state_dict(),
                       high=vanilla._network(width, 3).state_dict())
    else:
        weights = dict(main=vanilla._network(width, spec["outputs"]).state_dict())
    return api._artifact(weights, prep, spec, spec["stages"][-1])


class PPO9Test(unittest.TestCase):
    def test_all_fits_replay_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = 0
            for sym in ("IM", "ETF"):
                data, p = cases(sym), Provider(sym)
                refs = api.e0(data)
                baseline = api.prepare(data, p, refs)
                for i in api.METHODS:
                    if (sym == "IM" and i in (6, 7)) or (sym == "ETF" and i == 2):
                        with self.assertRaises(ValueError):
                            api.contract(i, sym)
                        continue
                    for matched in ([False, True] if i == 0 else [False]):
                        runs += 1
                        folder = Path(tmp)/f"{sym}-{i}-{matched}"
                        result = api.fit(i, data, p, folder, 2, 1, matched=matched, baseline=baseline)
                        self.assertGreater(result["updates"], 0)
                        report = api.read(folder/"training.json")
                        self.assertEqual(len(report["epochs"]), 2 if i == 12 else 1)
                        self.assertTrue(all(e["max_reward_error_bps"] < 1e-9 for e in report["epochs"]))
                        model = api.load(folder)
                        for zero in (False, True):
                            a = api.build(Provider(sym, zero=zero), model)
                            for case in data:
                                rows = [replay_case(a, case, "PPO", fill, True) for fill in ("queue","cross")]
                                self.assertEqual(len(a.steps), 0)
                                self.assertTrue(all(c["target"] % case[1].lot == 0 for c in a.logs))
                                self.assertTrue(all(c["slot"] < 14 for c in a.logs))
                                json.dumps(a.logs, allow_nan=False)
                                if i not in (8, 12):
                                    self.assertEqual(rows[0][0], rows[1][0])
                        with self.assertRaises(ValueError):
                            api.build(Provider(sym, "oracle"), model)
            self.assertEqual(runs, 25)

    def test_vanilla_exact_and_order_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sym in ("IM", "ETF"):
                old, new = Path(tmp)/sym/"old", Path(tmp)/sym/"new"
                data, p = cases(sym), Provider(sym)
                vanilla.fit(data, p, old, 0, 2)
                api.fit(0, data[::-1], p, new, 0, 2)
                expected, current = vanilla.load(old), api.load(new)
                for key in expected:
                    np.testing.assert_array_equal(expected[key], current[key])
                for case in data:
                    ref = vanilla.Executor(**SETTINGS[sym], provider=p, artifact=expected, trace=True)
                    self.assertEqual(replay_case(ref, case, "E8", "queue", True),
                                     replay_case(api.build(p, current), case, "E8", "queue", True))

    def test_deterministic_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, p = cases("IM"), Provider("IM", "blind")
            for method in (3, 9, 10):
                one, two = Path(tmp)/str(method)/"a", Path(tmp)/str(method)/"b"
                api.fit(method, data, p, one, 1, 1)
                continued = api.fit(method, data, p, one, 1, 2)
                direct = api.fit(method, data, p, two, 1, 2)
                self.assertEqual(continued, direct)
                self.assertEqual(len(api.load(two)["mean"]), 9)
                with self.assertRaises(ValueError):
                    api.fit(method, data, p, one, 2, 2)
                (one/"checkpoint.sha256").write_text("wrong")
                with self.assertRaises(ValueError):
                    api.load(one)

    def test_e0_fallback_and_residual(self):
        for sym in ("IM", "ETF"):
            p = Provider(sym)
            model = dummy(1, sym, p)
            for offsets in (True, False):
                force(model, (1 if sym == "IM" else 2) if offsets else -1)
                p.ready = offsets
                for case in cases(sym):
                    ref = ScheduledIOC(**SETTINGS[sym], trace=True)
                    current = api.build(p, model)
                    self.assertEqual(replay_case(ref, case, "E0", "queue")[0]["behavior_hash"],
                                     replay_case(current, case, "PPO", "queue")[0]["behavior_hash"])

    def test_diagnostic_modes_and_adaptive_parameters(self):
        for sym in ("IM", "ETF"):
            p = Provider(sym)
            case = cases(sym)[0]
            model = dummy(0, sym, p)
            for mode in ("sample", "expectation", "median", "two_stage"):
                a = api.diagnostic(p, model, mode)
                replay_case(a, case, "PPO", "queue")
                self.assertTrue(all(x["target"] % case[1].lot == 0 for x in a.logs))
                self.assertEqual(a.steps, [])
            model = dummy(4, sym, p)
            force(model, 4)
            a = api.build(p, model)
            replay_case(a, case, "PPO", "queue")
            first = a.logs[0]
            self.assertEqual(first["parameters"], api.center(sym))
            self.assertEqual(first["duplicate_targets"], 9-len(set(first["quantities"])))

    def test_gru_numpy_step_and_padding(self):
        module = api._module(9)
        net = module.network(21, 6)
        prep = dict(source="P1_s0", mean=[0.]*21, scale=[1.]*21)
        weights = api._artifact({"main":net.state_dict()}, prep, api.contract(9, "IM"), "main")
        a = api.build(Provider("IM"), weights)
        x = torch.randn(5, 21)
        valid = (True,)*6
        for start, stop in ((0, 3), (3, 5)):
            a.reset(None)
            h, _ = net.memory(net.projection(x[start:stop]).tanh())
            for row, expected in zip(x[start:stop], h, strict=True):
                probs, value = a.distribution(row.numpy(), valid, {})
                np.testing.assert_allclose(probs, net.actor(expected).softmax(0).detach().numpy(), atol=1e-6)
                self.assertAlmostEqual(value, net.critic(expected).item(), places=5)
        idx, h = next(module.sequences(net, x, [3, 2], torch.Generator().manual_seed(1)))
        self.assertEqual(sorted(idx.tolist()), list(range(5)))
        self.assertEqual(len(h), 5)

    def test_zero_mpc_and_expert(self):
        p = Provider("ETF")
        case = cases("ETF")[0]
        ref = MPC(**SETTINGS["ETF"], provider=p, trace=True)
        expected = replay_case(ref, case, "E5", "queue")[0]["behavior_hash"]
        for method, action in ((5, 4), (6, 2)):
            artifact = dummy(method, "ETF", p)
            force(artifact, action)
            got = replay_case(api.build(p, artifact), case, "PPO", "queue")[0]["behavior_hash"]
            self.assertEqual(expected, got)

    def test_stopping_and_hierarchy(self):
        p = Provider("IM")
        case = cases("IM")[0]
        model = dummy(2, "IM", p)
        force(model, 0)
        a = api.build(p, model)
        replay_case(a, case, "PPO", "queue")
        self.assertEqual([r["q"] for r in a.logs[:10]], [0]*9 + [1])
        model = dummy(12, "IM", p)
        force(model["high"], 1)
        force(model["low"], 0)
        a = api.build(p, model)
        replay_case(a, case, "PPO", "queue")
        self.assertEqual([r["slot"] for r in a.logs if "high" in r], [0, 4, 8, 12])
        self.assertEqual(a.logs[-1]["goal_end"], 14)
        self.assertEqual(a.counts["waits"], 14)

    def test_route_retry_and_latency(self):
        p = Provider("ETF")
        case = cases("ETF")[0]
        model = dummy(8, "ETF", p)
        force(model, 1)
        a = api.build(p, model)
        _, children = E.simulate(case[1], case[2], a, E.Sim())
        self.assertEqual(children[0].tif, "GTC")
        self.assertEqual(children[0].cancel, int(6.5*E.SEC))
        self.assertEqual(a.logs[1]["route_ts"], 9*E.SEC)

    def test_factorization_beta_and_masks(self):
        logits = torch.zeros(2, 4)
        mask = torch.tensor([[True, True, True], [True, True, False]])
        lp, ent = quantity_likelihood(logits, mask, torch.tensor([0, 1]), None)
        torch.testing.assert_close(lp.exp(), torch.tensor([.5,.5]))
        self.assertTrue(torch.isfinite(ent))
        extra = torch.tensor([[.5, 0.], [.5, 1.]])
        lp, _ = beta_likelihood(logits, mask, torch.tensor([1, 0]), extra)
        torch.testing.assert_close(lp.exp(), torch.tensor([.5,.5]))
        p = Provider("ETF")
        model = dummy(7, "ETF", p)
        force(model, 1)
        _, order, w, _ = cases("ETF")[0]
        state = E.State(order)
        state.tick, state.filled = w[0], order.quantity - order.lot
        target, detail = api.build(p, model).choose_target(state, 62500, w[0].ts)
        self.assertTrue(detail["single_positive"])
        self.assertIsNone(detail["fraction"])
        self.assertEqual(target, order.quantity)

    def test_segment_boundaries_gae_and_risk(self):
        amounts = api.rewards([1, 3, 6], (8., [(2,2.), (3,3.), (10,3.)]),
                              (4., [(3,1.), (4,1.), (8,2.)]))
        self.assertEqual(amounts, [4., -1., 1.])
        target = api.gae([(0,0,0,0,v) for v in (1.,2.,3.)], amounts)
        self.assertAlmostEqual(target[0], 4+.95*(-1+.95+.05*3)+.05*2)
        with self.assertRaises(ArithmeticError):
            api.rewards([], (10., []), (0., []))
        dual = np.zeros(2)
        penalty(dual, np.ones(2), np.array([0.,.2]))
        np.testing.assert_allclose(dual, [.01,.008])
        penalty(dual, np.zeros(2), np.ones(2))
        np.testing.assert_equal(dual, 0.)
        fees, threshold = penalties(np.arange(101))
        self.assertEqual(threshold, 95.)
        self.assertGreater(fees[-1], fees[0])
