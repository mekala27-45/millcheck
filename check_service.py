"""Probe the container on its loopback port using two known test cases."""
import json
from http.client import RemoteDisconnected
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def probe(base="http://127.0.0.1:8080"):
    # Port forwarding can accept and reset connections before Python binds.
    deadline = monotonic() + 15
    while True:
        try:
            with urlopen(base + "/health", timeout=2) as response:
                data = json.load(response)
            break
        except HTTPError:
            raise
        except (ConnectionError, RemoteDisconnected, TimeoutError, URLError):
            if monotonic() >= deadline:
                raise
            sleep(0.25)
    assert (data["status"], data["features"], data["classes"]) == ("ok", 27, 7)
    cases = json.loads(Path("docs/cases.json").read_text(encoding="utf-8"))[:2]
    payload = {"rows": [case["x"] for case in cases], "budget": 1}
    request = Request(base + "/predict", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=5) as response:
        results = json.load(response)["predictions"]
    first = min(range(len(cases)), key=lambda i: max(cases[i]["p"]))
    for index, (item, case) in enumerate(zip(results, cases, strict=True)):
        assert item["label"] == case["p"].index(max(case["p"]))
        assert item["review"] is (index == first)
        for score, ref in zip(item["probabilities"], case["p"], strict=True):
            assert abs(score - ref) < 1e-9
    print("Service ready. Both predictions and the review choice match the export.")


if __name__ == "__main__":
    probe()
