import unittest
import numpy as np
from development.predict.common.plan6_fit_neural import ArrayPopulation
from development.predict.method.ridge.plan6_model import alpha_candidates, resolve_alpha, fit_branch


class RidgeContract(unittest.TestCase):
    def test_duplicate_alpha_has_explicit_identity_and_alias(self):
        candidates = alpha_candidates(2000)
        self.assertEqual(len(candidates), 5)
        item = next(c for c in candidates if c["alpha"] == 20)
        self.assertEqual(item["identity"], {"kind": "fixed", "alpha": 20.})
        self.assertEqual(len(item["aliases"]), 2)

    def test_tie_stronger_alpha_and_outer_refit_uses_rho_identity(self):
        x, y = np.zeros((3000, 2)), np.zeros((3000, 1))
        validation = ArrayPopulation(x[:20], y[:20], np.ones((20, 1), bool), np.ones(20))
        model, result = fit_branch(x, y, np.ones(3000), validation)
        self.assertEqual(model.alpha, 30)
        self.assertEqual(result["selection"], {"kind": "rho", "rho": .01})
        outer, info = fit_branch(np.zeros((4000, 2)), np.zeros(4000), np.ones(4000), selection=result["selection"])
        self.assertEqual(outer.alpha, 40)
        self.assertIsNone(info["candidate_history"])
        self.assertEqual(resolve_alpha({"kind": "fixed", "alpha": 20}, 4000), 20)


if __name__ == "__main__":
    unittest.main()
