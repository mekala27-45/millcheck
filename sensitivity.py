"""Repeat the review replay on overlapping splits of the same data.

Only the split seed changes. These are sensitivity checks, not independent
trials or confidence intervals. Run with --check to verify the saved counts.
"""
import argparse
import json

import numpy as np

import train


REPORT = train.ROOT / "docs" / "sensitivity.json"
SPLITS = range(199, 219)


def replay(cases):
    """Use stable sorts so tied scores follow the shuffled test order."""
    p = np.array([case["p"] for case in cases], dtype=float)
    top = np.sort(p, axis=1)[:, -2:]
    # Lower scores rank first. Use negative entropy for the third policy.
    scores = {
        "confidence": top[:, 1],
        "margin": top[:, 1] - top[:, 0],
        "entropy": (p * np.log2(p, where=p > 0, out=np.zeros_like(p))).sum(axis=1),
    }
    orders = {key: np.argsort(values, kind="stable") for key, values in scores.items()}
    wrong = p.argmax(axis=1) != [case["y"] for case in cases]
    return {
        "errors": int(wrong.sum()),
        **{key: [0, *wrong[order].cumsum().tolist()] for key, order in orders.items()},
    }


def study():
    rows = []
    size = None
    for seed in SPLITS:
        _, cases = train.train(split_seed=seed)
        if size is not None and len(cases) != size:
            raise ValueError("Sensitivity comparisons require matching test sizes.")
        size = len(cases)
        rows.append({"seed": seed, **replay(cases)})
    return {"training_seed": train.SEED, "test": size, "splits": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without replacing the report.")
    args = parser.parse_args()
    report = study()
    if args.check:
        if report != json.loads(REPORT.read_text(encoding="utf-8")):
            raise SystemExit("Sensitivity counts differ from docs/sensitivity.json")
    else:
        REPORT.parent.mkdir(exist_ok=True)
        data = json.dumps(report, allow_nan=False, separators=(",", ":"))
        REPORT.write_text(data + "\n", encoding="utf-8", newline="\n")
    print(f"{'Verified' if args.check else 'Saved'} {len(SPLITS)} splits, "
          f"{report['test'] + 1} budgets and three policies.")


if __name__ == "__main__":
    main()
