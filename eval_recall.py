
"""
eval_recall.py: measure recall@k for each retriever.
No LLM calls, so it is free and fast.

Run:
    uv run eval_recall.py
    uv run eval_recall.py -k 5 --strict
"""

import argparse
import json
from collections import defaultdict

from retrievers import RETRIEVERS


def load_golden(path="golden.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def recall_at_k(retrieve, golden, k=5, strict=False):
    """Share of questions whose expected chunks came back in the top k."""

    # Must-refuse questions have no expected chunks, so skip them
    rows = [g for g in golden if g["chunk_ids"]]

    hits, misses = 0, []
    by_type = defaultdict(lambda: [0, 0])

    for g in rows:
        got = {c["id"] for c in retrieve(g["question"], k=k)}

        check = all if strict else any
        ok = check(cid in got for cid in g["chunk_ids"])

        hits += ok
        by_type[g["type"]][0] += ok
        by_type[g["type"]][1] += 1

        if not ok:
            misses.append({
                "question": g["question"],
                "wanted": g["chunk_ids"],
                "got": sorted(got)
            })

    return hits / len(rows), misses, dict(by_type)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-k",
        type=int,
        default=5,
        help="use the k you really send to the model"
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="multi part needs every chunk"
    )

    args = ap.parse_args()

    golden = load_golden()

    for name, retrieve in RETRIEVERS.items():
        score, misses, by_type = recall_at_k(
            retrieve, golden, args.k, args.strict
        )

        print(f"\n{name}: recall@{args.k} = {score:.2f}")

        for t, (h, n) in by_type.items():
            print(f"  {t:12} {h}/{n}")

        for m in misses:
            print(f"\n  MISS: {m['question']}")
            print(f"    wanted: {m['wanted']}")
            print(f"    got:    {m['got']}")


if __name__ == "__main__":
    main()
