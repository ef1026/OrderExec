"""Rendering checks on explicitly synthetic statistics, never final evidence."""
import copy
import io
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from development.report.export_plan6_figures import (comparison_figure,
    probability_figure, quantile_figure, monthly_figure, coverage_figure, latency_figure)


class ReportFigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def fixture(self):
        return [{'symbol': 'IM', 'split': 'synthetic_fixture', 'family': 'synthetic_model',
                 'seed_metrics': {'rmse': {'mean': [2.] * 6, 'sample_std': [.5] * 6},
                                  'pearson_ic': {'mean': [None] * 6, 'sample_std': [None] * 6}},
                 'baselines': {name: {'metrics': {'rmse': [5.] * 6}, 'family_daily': {'intervals': {
                     'mse_improvement_percent': {'observed': [-10.] * 6, 'lower': [-20.] * 6, 'upper': [-1.] * 6}}}}
                     for name in ('P2_ridge', 'zero')}}]

    def assert_png(self, fig):
        stream = io.BytesIO()
        fig.savefig(stream, format='png')
        self.assertTrue(stream.getvalue().startswith(b'\x89PNG'))

    def test_seed_rmse_is_not_recomputed_and_input_unchanged(self):
        data = self.fixture()
        original = copy.deepcopy(data)
        fig = comparison_figure(data, 'rmse')
        self.assertEqual([ax.patches[0].get_height() for ax in fig.axes], [2.] * 6)
        self.assertEqual(data, original)
        self.assert_png(fig)

    def test_negative_improvement_and_undefined_ic_are_preserved(self):
        data = self.fixture()
        fig = comparison_figure(data, 'mse_improvement_percent', 'P2_ridge')
        self.assertEqual(float(fig.axes[0].collections[0].get_offsets()[0, 1]), -10.)
        self.assert_png(fig)
        fig = comparison_figure(data, 'pearson_ic')
        self.assertTrue(np.isnan(fig.axes[0].patches[0].get_height()))
        self.assertEqual(fig.axes[-1].get_xticklabels()[0].get_text(), 'synthetic_model')
        self.assert_png(fig)

    def test_quantile_units_and_probability_undefined_bins(self):
        row = {'task': {'family': 'synthetic_model', 'symbol': 'IM', 'seed': 0},
               'split': 'synthetic_fixture', 'summary': {'quantile': {
                   'coverage_80': [.75] * 6, 'mean_width_ticks': [4.] * 6}, 'probability': [{
                   'reliability_bins': [{'predicted_frequency': [None, .3, .7],
                                         'actual_frequency': [None, .2, .8]}] * 3}] * 6}}
        fig = quantile_figure([row], 'IM', 'synthetic_fixture')
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [75.] * 6)
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [4.] * 6)
        self.assert_png(fig)
        self.assert_png(probability_figure(row, 0))

    def test_monthly_negative_improvement_and_missing_month_rejected(self):
        reference = [{'month': '2025-01', 'mean': {'S': 2.}, 'zero': {'S': 3.}},
                     {'month': '2025-02', 'mean': {'S': 0.}, 'zero': {'S': 0.}}]
        rows = [{'month': month, 'mean': {'S': 3.}, 'seed': seed, 'symbol': 'IM',
                 'split': 'synthetic_fixture', 'family': 'synthetic_model'}
                for seed in (0, 1, 2) for month in ('2025-01', '2025-02')]
        fig = monthly_figure(rows, reference)
        self.assertEqual(fig.axes[1].lines[0].get_ydata()[0], -50.)
        self.assertTrue(np.isnan(fig.axes[1].lines[0].get_ydata()[1]))
        self.assert_png(fig)
        with self.assertRaisesRegex(ValueError, 'coverage differs'):
            monthly_figure(rows[:-1], reference)

    def test_coverage_denominators_and_latency_batch_units(self):
        fig = coverage_figure({'symbol': 'IM', 'split': 'synthetic_fixture',
            'causal_ready_fraction': .5, 'causal_ready_count': 100,
            'valid_label_count': [80] * 6, 'complete_label_count': 70})
        self.assertEqual(fig.axes[0].patches[0].get_height(), 50.)
        self.assertEqual(fig.axes[1].patches[0].get_height(), 80.)
        self.assertEqual(fig.axes[1].lines[0].get_ydata()[0], 70.)
        self.assert_png(fig)
        rows = [{'task': {'family': 'synthetic_model', 'seed': 0}, 'device': 'cpu',
                 'measurements': [{'batch_size': batch, 'timings': {
                     key: {'p50_ms': value, 'p95_ms': value*2} for key in
                     ('feature_generation', 'cached_feature_model_path', 'feature_plus_model')}}
                     for batch, value in ((1, 2.), (128, 128.))]}]
        fig = latency_figure(rows, 'IM', 'mean')
        self.assertEqual(fig.axes[1].collections[0].get_offsets()[0, 0], 128.)
        self.assert_png(fig)


if __name__ == '__main__':
    unittest.main()
