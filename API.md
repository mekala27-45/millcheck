# Millcheck inference API

Use the local service to assign likely fault types and choose which detected
faults deserve a second look. The model has no healthy plate class. A
prediction cannot establish whether a plate is fit to ship. See the
[model card](MODEL.md) for the evaluation and limitations.

## Run locally

Start the service from the repository root with Python 3.11 or newer.
Inference uses the Python standard library and `docs/model.json`. No
installation, training run, database or API key is needed.

```sh
python serve.py
```

The default listener is `127.0.0.1:8000`. Use `--port` to change the port.
For Docker, publish the container port on the loopback interface only.

```sh
docker build -t millcheck .
docker run --rm -p 127.0.0.1:8000:8000 millcheck
```

The image runs as an unprivileged user and copies only the model and service
code. This is a local demonstration with no authentication, TLS or rate
limiting. Keep it off public networks. The service suppresses request logs
and stores no requests or predictions.

## Score one fault

In a second terminal, check readiness and submit one public example.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"rows":[[68,103,149046,149092,521,90,54,62926,104,135,1354,1,0,70,0.1004,0.6764,0.7609,0.0258,0.3889,0.8518,1,2.7168,1.5441,1.6628,0.2391,-0.0564,0.9998]]}'
```

The shipped model predicts label 1 (Z scratch) with about 93.08%
confidence. The default review budget is zero, so `review` is false.

## Assign a review budget

This Python example selects two of the first ten held-out cases. It sends
only the 27 raw measurements per row. The service standardizes them,
computes the logits and applies the fitted temperature before softmax.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

cases = json.loads(Path("docs/cases.json").read_text(encoding="utf-8"))
batch = {"rows": [case["x"] for case in cases[:10]], "budget": 2}
request = Request("http://127.0.0.1:8000/predict", json.dumps(batch).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request, timeout=5) as response:
    predictions = json.load(response)["predictions"]
for index, item in enumerate(predictions):
    if item["review"]:
        print(index, item["label"], max(item["probabilities"]))
```

The service marks the rows with the lowest maximum probability first.
Ties keep the original row order. Every response keeps the input order,
so a caller can match each prediction to its own record locally.

## Request and response

- `GET /health` reports status, number of features, number of classes and batch limit.
- `POST /predict` accepts a UTF-8 JSON object up to 1 MiB with `Content-Length`.
  Use `rows` and an optional integer `budget` from zero to the row count.
  Omit identifiers, labels and any extra keys.
- Send 1 to 512 rows. Each needs exactly 27 finite numbers in the
  [feature order](docs/core.mjs) of the source data, with absolute value
  at most 10¹². This bound protects the calculation. It does not check
  physical plausibility.
- The result contains a `predictions` array. Each entry has a zero-based
  `label`, a `probabilities` array of seven numbers and a boolean `review`.
  Class order is Pastry, Z scratch, K scratch, Stains, Dirtiness, Bumps,
  Other faults.

Invalid batches return HTTP 400 and one `error` message. No partial batch is
returned. Missing body length, oversized requests and unsupported media
types return 411, 413 and 415 respectively. The service has no file routes.

Run `python -m unittest -v test_serve` to compare HTTP predictions against
the exported reference probabilities and exercise request validation.
