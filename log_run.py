
import argparse
import csv
import datetime
import os

from eval_recall import load_golden, recall_at_k
from retrievers import RETRIEVERS

LOG = "experiments.csv"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--version", required=True,
                    choices=list(RETRIEVERS))
    ap.add_argument("--change", required=True,
                    help="The ONE thing you changed")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--faithful", type=int, default=0)
    ap.add_argument("--note", default="")

    args = ap.parse_args()

    score, _, _ = recall_at_k(
        RETRIEVERS[args.version],
        load_golden(),
        args.k
    )

    row = {
        "date": datetime.date.today().isoformat(),
        "version": args.version,
        "change": args.change,
        "k": args.k,
        f"recall@{args.k}": f"{score:.2f}",
        "faithful": args.faithful,
        "note": args.note
    }

    new_file = not os.path.exists(LOG)

    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())

        if new_file:
            w.writeheader()

        w.writerow(row)

    print("Logged:", row)


if __name__ == "__main__":
    main()
