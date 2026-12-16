import io
import unittest
import torch
from torch import nn

from development.predict.common.plan6_neural import (
    build, optimizer, seed_everything, direction_outputs, ordered_quantiles,
)
from development.predict.common.plan6_registry import NEURAL, SEQUENCE
from development.predict.common.plan6_losses import Objective


class NeuralContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def inputs(self):
        table, sequence = torch.randn(5, 84), torch.randn(5, 61, 12)
        sequence[:, :, 10] = 1
        return table, sequence

    def test_all_architectures_decay_shapes_serialization(self):
        table, sequence = self.inputs()
        for family in NEURAL:
            for config in "ABCD":
                seed_everything(0)
                model = build(family, 84, 12, 6, config)
                opt, names = optimizer(model, config)
                self.assertEqual(len(names["decay"])+len(names["exempt"]), len(list(model.parameters())))
                self.assertEqual(opt.param_groups[0]["weight_decay"], 1e-3 if config == "D" else 1e-4)
                self.assertEqual(opt.param_groups[1]["weight_decay"], 0)
                model.eval()
                with torch.no_grad():
                    expected = model(table, sequence)
                self.assertEqual(expected.shape, (5, 6))
                self.assertTrue(torch.isfinite(expected).all())
                stream = io.BytesIO()
                torch.save(model.state_dict(), stream)
                stream.seek(0)
                copy = build(family, 84, 12, 6, config).eval()
                copy.load_state_dict(torch.load(stream, weights_only=True))
                with torch.no_grad():
                    restored = copy(table, sequence)
                torch.testing.assert_close(expected, restored, rtol=0, atol=0)
                for layer in model.modules():
                    if isinstance(layer, nn.LayerNorm):
                        self.assertEqual(layer.eps, 1e-5)
                        for p in layer.parameters():
                            self.assertFalse(any(p is q for q in opt.param_groups[0]["params"]))
                # Dropout changes training predictions, while eval is repeatable.
                model.train()
                first, second = model(table, sequence), model(table, sequence)
                if family != "mlp" or config == "D":
                    self.assertFalse(torch.equal(first, second))
                first.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_encoder_causality_and_sample_state_reset(self):
        table, sequence = self.inputs()
        for family in SEQUENCE:
            seed_everything(0)
            model = build(family, 84, 12, 1, "A").eval()
            changed = sequence.clone()
            changed[:, 31:, :10] += 10
            with torch.no_grad():
                original = model.encode(sequence)
                later = model.encode(changed)
                torch.testing.assert_close(original[:, :31], later[:, :31], rtol=0, atol=0)
                batch = model(table, sequence)
                separate = torch.cat([model(table[i:i+1], sequence[i:i+1]) for i in range(5)])
                torch.testing.assert_close(batch, separate, rtol=1e-5, atol=1e-6)

    def test_transformer_invalid_keys_and_independent_layers(self):
        _, sequence = self.inputs()
        model = build("transformer", 84, 12, 1, "A").eval()
        sequence[:, :5, 10] = 0
        altered = sequence.clone()
        altered[:, :5, :10] += 999
        with torch.no_grad():
            a, b = model.encode(sequence), model.encode(altered)
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(model.blocks[0].ff1.weight, model.blocks[1].ff1.weight))

    def test_masked_objective_equal_horizon_weight_nan_zero_gradient(self):
        y = torch.tensor([[1., 2.], [3., float("nan")], [5., float("nan")]])
        valid = torch.isfinite(y)
        weight = torch.tensor([1., 2., 3.])
        raw = torch.zeros_like(y, requires_grad=True)
        objective = Objective.fit("T2", y, valid, weight)
        loss = objective.loss(raw, y, valid, weight)
        self.assertAlmostEqual(loss.item(), ((1+18+75)/6+4)/2, places=5)
        loss.backward()
        torch.testing.assert_close(raw.grad[~valid], torch.zeros(2), rtol=0, atol=0)
        gradient = raw.grad.clone()
        raw.grad.zero_()
        for start, end in ((0, 1), (1, 3)):
            objective.loss(raw[start:end], y[start:end], valid[start:end], weight[start:end], 3).backward()
        torch.testing.assert_close(raw.grad, gradient, rtol=0, atol=0)

    def test_direction_missing_classes_and_additive_loss(self):
        y = torch.tensor([[-2.], [0.], [-1.]])
        weight, valid = torch.tensor([1., 2., 3.]), torch.ones_like(y, dtype=torch.bool)
        objective = Objective.fit("T3", y, valid, weight)
        raw = torch.zeros(3, 5, requires_grad=True)
        mean, probabilities, amplitude = direction_outputs(raw, objective.present)
        torch.testing.assert_close(probabilities[:, 2], torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(amplitude[:, 0], torch.zeros(3), rtol=0, atol=0)
        self.assertTrue((mean < 0).all())
        loss = objective.loss(raw, y, valid, weight)
        loss.backward()
        gradient = raw.grad.clone()
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(gradient[:, 2].abs().sum(), 0)
        self.assertEqual(gradient[:, 3].abs().sum(), 0)
        raw.grad.zero_()
        for i in range(3):
            objective.loss(raw[i:i+1], y[i:i+1], valid[i:i+1], weight[i:i+1], 3).backward()
        torch.testing.assert_close(raw.grad, gradient)

    def test_quantiles_are_ordered_and_pinball_uses_all_three(self):
        raw = torch.zeros(2, 3, requires_grad=True)
        q = ordered_quantiles(raw)
        self.assertTrue((q[:, 0] < q[:, 1]).all() and (q[:, 1] < q[:, 2]).all())
        y, valid, weight = torch.tensor([[-1.], [1.]]), torch.ones(2, 1, dtype=torch.bool), torch.ones(2)
        loss = Objective.fit("T4", y, valid, weight).loss(raw, y, valid, weight)
        tau, e = torch.tensor([.1, .5, .9]), y-q
        torch.testing.assert_close(loss, torch.maximum(tau*e, (tau-1)*e).mean())


if __name__ == "__main__":
    unittest.main()
