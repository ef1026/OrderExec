"""Exact leaf-label empirical distributions shared by ExtraTrees and RF (T4/W0)."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from scipy import sparse


@dataclass
class LeafDistribution:
    values: np.ndarray
    mass: sparse.csr_matrix
    leaf_ids: list
    offsets: np.ndarray
    leaf_totals: np.ndarray
    audit: dict

    @classmethod
    def fit(cls, forest, x, y, weight):
        if y.ndim != 1 or len(x) != len(y) or not np.isfinite(y).all():
            raise ValueError("forest distribution requires one finite target")
        if not np.array_equal(weight, np.ones(len(y))):
            raise ValueError("registered forest quantiles are W0 only")
        values, codes = np.unique(y, return_inverse=True)
        ids, matrices, offsets, all_totals, max_mean_error = [], [], [0], [], 0.
        # Use the frozen sklearn sampler, one tree at a time. In sklearn 1.9,
        # bootstrap fitting weights are multiplicities, not multiplicity*weight.
        samples = forest._get_estimators_indices()
        for tree, sample in zip(forest.estimators_, samples, strict=True):
            fitted_weight = np.bincount(sample, minlength=len(y)).astype(float) if forest.bootstrap else weight
            leaves = tree.apply(x)
            leaf_ids = np.flatnonzero(tree.tree_.children_left == -1)
            leaf_codes = np.searchsorted(leaf_ids, leaves)
            if not np.array_equal(leaf_ids[leaf_codes], leaves):
                raise ValueError("non-leaf apply result")
            histogram = sparse.coo_matrix((fitted_weight, (leaf_codes, codes)),
                                           shape=(len(leaf_ids), len(values))).tocsr()
            histogram.eliminate_zeros()
            totals = np.asarray(histogram.sum(axis=1)).ravel()
            np.testing.assert_allclose(totals, tree.tree_.weighted_n_node_samples[leaf_ids], rtol=1e-12, atol=1e-10)
            if (totals <= 0).any():
                raise ValueError("empty fitted leaf")
            histogram.data /= np.repeat(totals, np.diff(histogram.indptr))
            all_totals.append(totals.astype(np.int64))
            predicted_mean = np.asarray(histogram@values).ravel()
            tree_mean = tree.tree_.value[leaf_ids, 0, 0]
            np.testing.assert_allclose(predicted_mean, tree_mean, rtol=1e-10, atol=1e-10)
            max_mean_error = max(max_mean_error, float(np.max(abs(predicted_mean-tree_mean))))
            ids.append(leaf_ids)
            matrices.append(histogram)
            offsets.append(offsets[-1]+len(leaf_ids))
        return cls(values, sparse.vstack(matrices, format="csr"), ids, np.asarray(offsets), np.concatenate(all_totals),
                   {"trees": len(ids), "training_rows": len(y), "unique_labels": len(values),
                    "bootstrap": forest.bootstrap, "max_leaf_mean_error": max_mean_error,
                    "effective_weights": "bootstrap_multiplicity" if forest.bootstrap else "unit_weight"})

    def probabilities(self, forest, x):
        if len(forest.estimators_) != len(self.leaf_ids):
            raise ValueError("forest/distribution identity mismatch")
        count = len(self.leaf_ids)
        columns = np.empty((len(x), count), np.int64)
        for j, (tree, ids) in enumerate(zip(forest.estimators_, self.leaf_ids)):
            leaves = tree.apply(x)
            local = np.searchsorted(ids, leaves)
            if (local >= len(ids)).any() or not np.array_equal(ids[local], leaves):
                raise ValueError("unknown leaf")
            columns[:, j] = local+self.offsets[j]
        selector = sparse.csr_matrix((np.full(columns.size, 1/count), columns.ravel(),
                                      np.arange(len(x)+1)*count), shape=(len(x), self.mass.shape[0]))
        probability = (selector@self.mass).toarray()
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=1e-12, atol=1e-12)
        return probability

    def exact_boundary_quantile(self, forest, row, tau, support):
        """Resolve floating CDF ties using rational bootstrap/unit counts (W0).

        This is used only when the floating CDF is within its accumulation error
        bound of tau; it avoids moving a discrete quantile to the next label.
        """
        rows = [self.offsets[j]+np.searchsorted(self.leaf_ids[j], tree.apply(row)[0])
                for j, tree in enumerate(forest.estimators_)]
        target = Fraction(str(tau))*len(rows)

        def cumulative(index):
            total = Fraction(0)
            for leaf in rows:
                start, stop = self.mass.indptr[leaf:leaf+2]
                end = start+np.searchsorted(self.mass.indices[start:stop], index, side="right")
                denominator = int(self.leaf_totals[leaf])
                count = int(np.rint(self.mass.data[start:end]*denominator).sum())
                total += Fraction(count, denominator)
            return total

        low, high = 0, len(support)-1
        while low < high:
            middle = (low+high)//2
            if cumulative(support[middle]) >= target:
                high = middle
            else:
                low = middle+1
        return support[low]

    def predict(self, forest, x, batch_size=256):
        result = []
        for start in range(0, len(x), batch_size):
            batch = x[start:start+batch_size]
            probability = self.probabilities(forest, batch)
            cdf = probability.cumsum(axis=1)
            cdf[:, -1] = 1.  # only the floating-point accumulation tail is corrected
            indices = np.column_stack([(cdf >= tau).argmax(axis=1) for tau in (.1, .5, .9)])
            error_bound = 4*np.finfo(float).eps*(len(self.values)+len(self.leaf_ids))
            for i in range(len(batch)):
                support = np.flatnonzero(probability[i] > 0)
                for j, tau in enumerate((.1, .5, .9)):
                    k = indices[i, j]
                    if abs(cdf[i, k]-tau) <= error_bound or (k and abs(cdf[i, k-1]-tau) <= error_bound):
                        indices[i, j] = self.exact_boundary_quantile(forest, batch[i:i+1], tau, support)
            result.append(self.values[indices])
        return np.concatenate(result) if result else np.empty((0, 3))
