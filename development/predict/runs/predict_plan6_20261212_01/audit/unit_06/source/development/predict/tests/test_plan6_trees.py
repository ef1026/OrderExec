import io
import json
import unittest
import joblib
import numpy as np

from development.predict.common.plan6_trees import fit_branch, predict_branch, FORESTS


class TreeApiContract(unittest.TestCase):
    def test_all_supported_branch_objectives_and_reload(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1200, 4))
        target = x[:, 0]+rng.normal(size=1200)
        weight = np.ones(1200)
        for family in ("lightgbm", "catboost", "xgboost", *FORESTS):
            objectives = ["regression", "classification"]
            if family not in FORESTS:
                objectives.append("quantile")
            if family in ("catboost", *FORESTS):
                objectives.append("joint")
            if family == "catboost":
                objectives.append("masked")
            for objective in objectives:
                with self.subTest(family=family, objective=objective):
                    y = target.copy()
                    if objective == "classification":
                        y = np.where(y < -.5, 0, np.where(y > .5, 2, 1))
                    elif objective in ("joint", "masked"):
                        y = np.column_stack([target*(i+1) for i in range(6)])
                        if objective == "masked":
                            for h in range(6):
                                y[h::7, h] = np.nan
                    model, info = fit_branch(family, "A", 0, objective, x[:1000], y[:1000], weight[:1000],
                        validation=(x[1000:], y[1000:], weight[1000:]), rounds=4, quantile=.5)
                    expected = predict_branch(model, family, x[1000:], objective == "classification")
                    self.assertTrue(np.isfinite(expected).all())
                    self.assertGreaterEqual(info["best_rounds"], 1)
                    self.assertLessEqual(info["best_rounds"], 4)
                    json.dumps(info, allow_nan=False)
                    stream = io.BytesIO()
                    joblib.dump(model, stream)
                    stream.seek(0)
                    loaded = joblib.load(stream)
                    actual = predict_branch(loaded, family, x[1000:], objective == "classification")
                    np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    unittest.main()
