"""Black-box HTTP tests against the checked-in NumPy replay, using only stdlib."""
from contextlib import closing, redirect_stderr, redirect_stdout
import http.client
import io
import json
import math
import threading
import unittest

from serve import MAX_BYTES, MAX_ROWS, MODEL, Model, Server


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = Model(json.loads(MODEL.read_text(encoding="utf-8")))
        cls.cases = json.loads(MODEL.with_name("cases.json").read_text(encoding="utf-8"))
        cls.rows = [case["x"] for case in cls.cases]
        cls.server = Server(("127.0.0.1", 0), model)
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, method, path, body=b"", headers=()):
        with closing(http.client.HTTPConnection(*self.server.server_address, timeout=10)) as con:
            con.putrequest(method, path)
            for key, value in headers:
                con.putheader(key, value)
            con.endheaders(body)
            response = con.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertEqual(response.getheader("Content-Type"), "application/json; charset=utf-8")
            return response.status, json.loads(response.read())

    def predict(self, payload, status=200):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        result, data = self.request("POST", "/predict", body, [
            ("Content-Length", str(len(body))), ("Content-Type", "application/json")])
        self.assertEqual(result, status)
        if status != 200:
            self.assertEqual(set(data), {"error"})
            return data
        return data["predictions"]

    def test_all_held_out_rows_agree_with_reference_and_review_order(self):
        predictions = self.predict({"rows": self.rows, "budget": 40})
        self.assertEqual(len(predictions), len(self.cases))
        ranking = sorted(range(len(self.cases)), key=lambda i: max(self.cases[i]["p"]))
        for i, (case, prediction) in enumerate(zip(self.cases, predictions)):
            self.assertEqual(set(prediction), {"label", "probabilities", "review"})
            self.assertEqual(prediction["label"], case["p"].index(max(case["p"])))
            self.assertIs(prediction["review"], i in ranking[:40])
            p = prediction["probabilities"]
            self.assertEqual(len(p), 7)
            self.assertAlmostEqual(sum(p), 1.0, places=12)
            for actual, expected in zip(p, case["p"]):
                self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_equal_confidence_uses_first_row_and_budget_defaults_to_zero(self):
        rows = [self.rows[0]] * 3
        for budget in (None, 0, 1, 3):
            payload = {"rows": rows}
            if budget is not None:
                payload["budget"] = budget
            flags = [item["review"] for item in self.predict(payload)]
            self.assertEqual(flags, [i < (budget or 0) for i in range(3)])

    def test_maximum_batch_and_extreme_inputs_have_finite_outputs(self):
        rows = [[1e12, -1e12] * 13 + [1e12]] * MAX_ROWS
        predictions = self.predict({"rows": rows})
        self.assertEqual(len(predictions), MAX_ROWS)
        self.assertTrue(all(math.isfinite(x) for x in predictions[0]["probabilities"]))
        self.assertAlmostEqual(sum(predictions[0]["probabilities"]), 1.0)

    def test_reject_invalid_shape_values_and_budget_without_partial_results(self):
        row = self.rows[0]
        for payload in (None, [], {}, {"rows": []}, {"rows": [row] * (MAX_ROWS + 1)},
                        {"rows": [row], "y": [0]}, {"rows": [row, row[1:]]},
                        {"rows": [row + [1]]}, {"rows": ["a" * 27]}):
            self.predict(payload, 400)
        for bad in (True, None, "4", [], 1e13, math.inf, -math.inf, math.nan, 10**500):
            self.predict({"rows": [row, [bad] + row[1:]]}, 400)
        for budget in (-1, 2, 0.5, 1.0, True, "1", None):
            self.predict({"rows": [row], "budget": budget}, 400)

    def test_refuse_malformed_utf8_json_and_duplicate_fields(self):
        rows = json.dumps([self.rows[0]]).encode()
        for body in (b"", b"{", b"\xff", b"[" * 2000,
                     b'{"rows":[],"rows":' + rows + b'}',
                     b'{"rows":' + rows + b',"budget":0,"budget":1}'):
            self.predict(body, 400)

    def test_validate_framing_before_reading_large_bodies(self):
        content = ("Content-Type", "application/json")
        length = ("Content-Length", "10")
        for status, headers in (
            (411, [content]), (415, [("Content-Type", "text/plain")]),
            (400, [content, length, length]), (400, [content, ("Content-Length", "-1")]),
            (400, [content, ("Transfer-Encoding", "chunked")]),
            (413, [content, ("Content-Length", str(MAX_BYTES + 1))]),
        ):
            self.assertEqual(self.request("POST", "/predict", headers=headers)[0], status)

    def test_api_only_and_no_logging_of_requests(self):
        log = io.StringIO()
        with redirect_stderr(log), redirect_stdout(log):
            status, data = self.request("GET", "/health")
            self.assertEqual((status, data["status"], data["features"], data["classes"]), (200, "ok", 27, 7))
            self.assertEqual(self.request("GET", "/predict")[0], 405)
            self.assertEqual(self.request("POST", "/health")[0], 405)
            self.assertEqual(self.request("GET", "/docs/model.json")[0], 404)
            status, error = self.request("GET", "/?id=private-row")
            self.assertEqual(status, 404)
            self.assertNotIn("private-row", str(error))
            self.assertNotIn("private-row", str(self.predict({"rows": ["private-row"]}, 400)))
            self.predict({"rows": [self.rows[0]]})
        self.assertEqual(log.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
