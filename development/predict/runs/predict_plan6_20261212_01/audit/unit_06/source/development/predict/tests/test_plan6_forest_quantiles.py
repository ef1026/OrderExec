import io
import unittest
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from development.predict.method.extra_trees.plan6_quantiles import LeafDistribution
from development.predict.common.plan6_trees import predict_branch


class ForestQuantileContract(unittest.TestCase):
    def test_one_leaf_uses_labels_not_tree_means(self):
        x, y = np.zeros((10, 1)), np.arange(10, dtype=float)
        model = ExtraTreesRegressor(n_estimators=3, min_samples_leaf=10, random_state=0).fit(x, y)
        distribution = LeafDistribution.fit(model, x, y, np.ones(10))
        np.testing.assert_array_equal(distribution.predict(model, x[:1]), [[0, 4, 8]])
        # Each tree mean is 4.5, whose quantiles would all be wrong here.
        np.testing.assert_array_equal(model.predict(x[:1]), [4.5])

    def test_bootstrap_mass_manual_distribution_reload_and_mean(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(120, 3))
        y = np.rint(4*x[:, 0])
        for cls, family in ((ExtraTreesRegressor, "extra_trees"), (RandomForestRegressor, "random_forest")):
            kwargs = dict(n_estimators=7, min_samples_leaf=10, random_state=0, n_jobs=2)
            if family == "random_forest":
                kwargs["max_samples"] = .7
            model = cls(**kwargs).fit(x, y, sample_weight=np.ones(len(y)))
            dist = LeafDistribution.fit(model, x, y, np.ones(len(y)))
            expected_mass = np.zeros((5, len(y)))
            for tree, indices in zip(model.estimators_, model.estimators_samples_):
                weights = np.bincount(indices, minlength=len(y)) if model.bootstrap else np.ones(len(y))
                fit_leaves, leaves = tree.apply(x), tree.apply(x[:5])
                for i, leaf in enumerate(leaves):
                    w = weights*(fit_leaves == leaf)
                    expected_mass[i] += w/w.sum()/7
            order = np.argsort(y)
            cdf = expected_mass[:, order].cumsum(1)
            expected = np.column_stack([y[order[(cdf >= q).argmax(1)]] for q in (.1, .5, .9)])
            np.testing.assert_array_equal(dist.predict(model, x[:5]), expected)
            np.testing.assert_allclose(dist.probabilities(model, x[:5])@dist.values,
                                       predict_branch(model, family, x[:5]), rtol=1e-12, atol=1e-12)
            stream = io.BytesIO()
            joblib.dump(dist, stream, compress=3)
            stream.seek(0)
            restored = joblib.load(stream)
            np.testing.assert_array_equal(restored.predict(model, x[:5]), expected)


if __name__ == "__main__":
    unittest.main()
