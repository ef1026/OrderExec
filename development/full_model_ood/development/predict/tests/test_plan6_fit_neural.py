import unittest
import numpy as np
import torch

from development.predict.common.plan6_fit_neural import ArrayPopulation, fit_neural, validation_loss, state_hash, clip_gradients
from development.predict.common.plan6_neural import build


class NeuralFitContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def population(self, mode="T1"):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(71, 4)).astype(np.float32)
        y = x[:, :1]*.5
        valid = np.ones_like(y, bool)
        if mode == "T2":
            y = np.tile(y, (1, 6))
            valid = rng.uniform(size=y.shape) > .3
            y[~valid] = np.nan
        return ArrayPopulation(x, y, valid, np.linspace(.5, 2, len(x), dtype=np.float32))

    def test_microbatch_update_equivalence_and_fixed_refit(self):
        # No dropout in MLP-A: split accumulation should preserve the full batch update.
        data = self.population("T2")
        full, a = fit_neural("mlp", "A", 0, "T2", data, None, 4, 0, 6,
                             epochs=2, early_stopping=False)
        micro, b = fit_neural("mlp", "A", 0, "T2", data, None, 4, 0, 6,
                              epochs=2, early_stopping=False, microbatch_size=13)
        self.assertEqual(a["epochs_executed"], 2)
        self.assertEqual(a["best_epoch"], 2)
        self.assertIsNone(a["best_validation_loss"])
        self.assertEqual(a["initial_state_sha256"], b["initial_state_sha256"])
        for p, q in zip(full.parameters(), micro.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)

    def test_inner_returns_best_checkpoint_and_repeatable_fit(self):
        data = self.population()
        model, info = fit_neural("mlp", "A", 1, "T1", data, data, 4, 0, 1, epochs=4)
        actual = validation_loss(model, data, "T1", data.objective("T1"), "cpu", 1024)
        self.assertAlmostEqual(actual, info["best_validation_loss"], places=7)
        copy, other = fit_neural("mlp", "A", 1, "T1", data, data, 4, 0, 1, epochs=4)
        self.assertEqual(state_hash(model), state_hash(copy))
        self.assertEqual(info["best_epoch"], other["best_epoch"])

    def test_finite_large_gradients_clip_without_float32_norm_overflow(self):
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.full_like(model.weight, 1e21)
        model.bias.grad = torch.full_like(model.bias, 1e21)
        norm = clip_gradients(model)
        self.assertTrue(np.isfinite(norm))
        actual = torch.linalg.vector_norm(torch.cat([p.grad.ravel().double() for p in model.parameters()])).item()
        self.assertAlmostEqual(actual, 1., places=6)
        self.assertTrue(all(p.grad.dtype == torch.float32 for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
