"""Training invariants and independent checks of the shipped replay."""
import json
import unittest

import numpy as np

import train


class SplitTests(unittest.TestCase):
    def test_unique_groups_stay_together_and_ignore_input_order(self):
        x = np.arange(36).reshape(12, 3)
        repeated = np.vstack([x, x[[2, 2, 8]]])
        groups = train.split(repeated)
        self.assertEqual(sorted(np.concatenate(groups)), list(range(len(repeated))))
        sets = [set(map(tuple, repeated[g])) for g in groups]
        self.assertEqual(sum(map(len, sets)), len(x))
        reversed_x = repeated[::-1]
        self.assertEqual(sets, [set(map(tuple, reversed_x[g])) for g in train.split(reversed_x)])

    def test_constant_features_have_finite_scale(self):
        mean, scale = train.standardize(np.array([[2, 1], [2, 5]]))
        np.testing.assert_array_equal(mean, [2, 3])
        np.testing.assert_array_equal(scale, [1, 2])


class ModelTests(unittest.TestCase):
    def test_backprop_matches_numerical_derivative_for_each_layer(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(5, 3))
        y = np.array([0, 1, 0, 0, 1])
        layers = [(rng.normal(size=(m, n)), rng.normal(size=n))
                  for m, n in [(3, 4), (4, 3), (3, 2)]]
        gradients = train.gradients(x, y, layers)
        delta = 1e-6
        for layer, pair in zip(layers, gradients):
            for param, grad in zip(layer, pair):
                for index in np.ndindex(param.shape):
                    initial = param[index]
                    param[index] = initial + delta
                    plus = train.nll(train.forward(x, layers)[-1], y)
                    param[index] = initial - delta
                    minus = train.nll(train.forward(x, layers)[-1], y)
                    param[index] = initial
                    self.assertAlmostEqual(grad[index], (plus - minus) / (2 * delta), places=6)

    def test_temperature_corrects_overconfidence_without_swapping_labels(self):
        z = np.array([[10003.0, 10000.0]] * 4)
        y = np.array([0, 0, 0, 1])
        t = train.temperature(z, y)
        self.assertGreater(t, 1)
        self.assertLess(train.nll(z / t, y), train.nll(z, y))
        np.testing.assert_array_equal(z.argmax(axis=1), (z / t).argmax(axis=1))
        self.assertAlmostEqual(np.exp(train.log_probs(z / t))[0, 0], 0.75, places=7)

    def test_metrics_weight_confidence_bins_by_count(self):
        z = np.log([[0.8, 0.2], [0.8, 0.2], [0.4, 0.6]])
        result = train.metrics(z, np.array([0, 1, 1]))
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["ece"], (2 * 0.3 + 0.4) / 3)
        # Classes with neither predictions nor support contribute zero.
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 2 / 3) / 7)

    def test_same_seed_reproduces_fit(self):
        x = np.arange(180).reshape(60, 3) / 100
        y = np.arange(len(x)) % 7
        a = train.fit(x, y, [4, 3], epochs=2)
        b = train.fit(x, y, [4, 3], epochs=2)
        for layer_a, layer_b in zip(a, b):
            for p, q in zip(layer_a, layer_b):
                np.testing.assert_array_equal(p, q)


class PublishedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = train.ROOT / "docs"
        cls.model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        cls.cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
        cls.x, cls.y = train.load()
        cls.fit, cls.cal, cls.test = train.split(cls.x)

    def test_only_test_rows_are_exported_and_only_training_statistics_are_used(self):
        self.assertEqual(self.model["source_sha256"], train.SHA256)
        self.assertEqual([len(self.fit), len(self.cal), len(self.test)], [1165, 388, 388])
        np.testing.assert_allclose(self.model["mean"], self.x[self.fit].mean(0))
        np.testing.assert_allclose(self.model["scale"], self.x[self.fit].std(0))
        np.testing.assert_array_equal([c["id"] for c in self.cases], self.test + 1)
        np.testing.assert_array_equal([c["x"] for c in self.cases], self.x[self.test])
        np.testing.assert_array_equal([c["y"] for c in self.cases], self.y[self.test])

    def test_stored_weights_reproduce_every_probability_and_metric(self):
        # Do not use the training forward pass or its softmax for this check.
        model = self.model
        z = (self.x - model["mean"]) / model["scale"]
        for i, layer in enumerate(model["layers"]):
            z = z @ layer["w"] + layer["b"]
            if i < len(model["layers"]) - 1:
                z[z < 0] = 0
        t = model["temperature"]
        self.assertAlmostEqual(train.temperature(z[self.cal], self.y[self.cal]), t, places=9)
        shifted = z[self.test] / t
        p = np.exp(shifted - shifted.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(p, [case["p"] for case in self.cases], rtol=1e-9, atol=1e-12)
        for name, logits in [("before", z[self.test]), ("after", shifted)]:
            for metric, value in train.metrics(logits, self.y[self.test]).items():
                self.assertAlmostEqual(value, model["metrics"][name][metric], places=10)

    def test_paired_predictions_match_the_model_card(self):
        # Compare the two scores on the same record, regardless of export order.
        truth = self.y[[case["id"] - 1 for case in self.cases]]
        linear = np.array([case["linear"] for case in self.cases])
        self.assertEqual(linear.shape, (len(self.test), train.CLASSES))
        self.assertTrue(np.all((linear > 0) & (linear <= 1)))
        np.testing.assert_allclose(linear.sum(axis=1), 1, atol=1e-12, rtol=0)
        for metric, value in train.metrics(np.log(linear), truth).items():
            self.assertAlmostEqual(value, self.model["metrics"]["baseline"][metric], places=10)
        linear_right = linear.argmax(axis=1) == truth
        network_right = np.argmax([case["p"] for case in self.cases], axis=1) == truth
        self.assertEqual(np.count_nonzero(network_right & ~linear_right), 43)
        self.assertEqual(np.count_nonzero(linear_right & ~network_right), 27)
        self.assertEqual(np.count_nonzero(~linear_right & ~network_right), 65)
        self.assertEqual(np.count_nonzero(linear_right & network_right), 253)


if __name__ == "__main__":
    unittest.main()
