"""Local, standard-library inference for Millcheck's exported classifier."""
from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MODEL = Path(__file__).resolve().parent / "docs" / "model.json"
FEATURES = 27
CLASSES = 7
MAX_ROWS = 512
MAX_BYTES = 1_048_576


def _number(x):
    # Exclude booleans, non-finite floats and unreasonably large JSON numbers.
    return type(x) in (int, float) and -1e12 <= x <= 1e12


def _vector(values, size):
    return isinstance(values, list) and len(values) == size and all(map(_number, values))


class Model:
    def __init__(self, data):
        self.mean, self.scale = data["mean"], data["scale"]
        self.temperature = data["temperature"]
        if not (_vector(self.mean, FEATURES) and _vector(self.scale, FEATURES)
                and min(self.scale) > 0 and _number(self.temperature) and self.temperature > 0):
            raise ValueError("invalid model normalization or temperature")
        self.layers = []
        width = FEATURES
        for layer in data["layers"]:
            weights, bias = layer["w"], layer["b"]
            if not (isinstance(bias, list) and bias and all(map(_number, bias))
                    and isinstance(weights, list) and len(weights) == width
                    and all(_vector(row, len(bias)) for row in weights)):
                raise ValueError("invalid model layer")
            # Each output uses one column of the exported input-by-output matrix.
            self.layers.append(tuple(zip(zip(*weights), bias)))
            width = len(bias)
        if width != CLASSES:
            raise ValueError("invalid model output width")

    def probabilities(self, row):
        values = [(x - m) / s for x, m, s in zip(row, self.mean, self.scale)]
        for i, layer in enumerate(self.layers):
            values = [math.fsum(x * w for x, w in zip(values, column)) + bias
                      for column, bias in layer]
            if i + 1 < len(self.layers):
                values = [max(0.0, x) for x in values]
        peak = max(values)
        weights = [math.exp((x - peak) / self.temperature) for x in values]
        total = math.fsum(weights)
        return [x / total for x in weights]

    def predict(self, payload):
        if not isinstance(payload, dict) or payload.keys() - {"rows", "budget"}:
            raise ValueError("expected rows and an optional budget")
        rows = payload.get("rows")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
            raise ValueError(f"rows must contain 1 to {MAX_ROWS} measurements")
        budget = payload.get("budget", 0)
        if type(budget) is not int or not 0 <= budget <= len(rows):
            raise ValueError("budget must be an integer from zero to the row count")
        if not all(_vector(row, FEATURES) for row in rows):
            raise ValueError(f"each row needs {FEATURES} finite numbers between -1e12 and 1e12")

        predictions = []
        for row in rows:
            p = self.probabilities(row)
            predictions.append({"label": p.index(max(p)), "probabilities": p, "review": False})
        # Stable sorting breaks ties in input order. Mark the original objects
        # so the caller can still match predictions to rows by position.
        for item in sorted(predictions, key=lambda item: max(item["probabilities"]))[:budget]:
            item["review"] = True
        return {"predictions": predictions}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # BaseHTTPRequestHandler otherwise logs full request targets on errors.
        pass

    def _reply(self, status, result, allow=None):
        body = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        if allow:
            self.send_header("Allow", allow)
        self.end_headers()
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        # Never reflect an invalid request line, URL or method in the response.
        if code == 501:
            return self._route_error()
        self._reply(code, {"error": "invalid HTTP request"})

    def _route_error(self):
        allow = {"/health": "GET", "/predict": "POST"}.get(self.path)
        if allow:
            return self._reply(405, {"error": "method not allowed"}, allow)
        self._reply(404, {"error": "route not found"})

    def do_GET(self):
        if self.path != "/health":
            return self._route_error()
        self._reply(200, {"status": "ok", "features": FEATURES, "classes": CLASSES, "max_rows": MAX_ROWS})

    def do_POST(self):
        if self.path != "/predict":
            return self._route_error()
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"
                or self.headers.get_content_charset("utf-8") != "utf-8"):
            return self._reply(415, {"error": "use application/json and UTF-8"})
        if "Transfer-Encoding" in self.headers:
            return self._reply(400, {"error": "transfer encoding is unsupported"})
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            return self._reply(411, {"error": "Content-Length required"})
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            return self._reply(400, {"error": "invalid Content-Length"})
        if len(lengths[0]) > 10 or int(lengths[0]) > MAX_BYTES:
            return self._reply(413, {"error": "body exceeds 1 MiB"})
        length = int(lengths[0])
        body = self.rfile.read(length)
        if len(body) != length:
            return self._reply(400, {"error": "incomplete body"})
        try:
            payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            return self._reply(400, {"error": "expected UTF-8 JSON with unique fields"})
        try:
            result = self.server.model.predict(payload)
        except ValueError as error:
            return self._reply(400, {"error": str(error)})
        self._reply(200, result)


class Server(ThreadingHTTPServer):
    def __init__(self, address, model):
        self.model = model
        super().__init__(address, Handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    model = Model(json.loads(MODEL.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields))
    with Server((args.host, args.port), model) as server:
        print(f"Millcheck listening on port {server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
