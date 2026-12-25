
import argparse
import csv
import json

from pydantic import BaseModel

from llm import answer_question, generate
from retrievers import RETRIEVERS


class Verdict(BaseModel):
    unsupported_claims: list[str]
    faithful: bool


JUDGE = """List every claim in the ANSWER that the CONTEXT does not support.
Quote the claim. Then set faithful to true only if the list is empty.
Judge only support, not style or helpfulness."""


def judge(answer, hits):
    ctx = "\n\n".join(
        f"[{h['id']}] {h['text']}" for h in hits
    )

    return generate(
        f"{JUDGE}\nCONTEXT:\n{ctx}\nANSWER:\n{answer}",
        schema=Verdict,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--version",
        default="v1",
        choices=list(RETRIEVERS)
    )
    ap.add_argument("-n", type=int, default=10,
                    help="How many questions to judge")
    ap.add_argument("-k", type=int, default=5)

    args = ap.parse_args()

    golden = json.load(
        open("golden.json", encoding="utf-8")
    )[:args.n]

    retrieve = RETRIEVERS[args.version]

    rows, faithful = [], 0

    for g in golden:
        hits = retrieve(g["question"], args.k)

        ans = answer_question(g["question"], hits)
        v = judge(ans.answer, hits)

        faithful += v.faithful

        rows.append({
            "question": g["question"],
            "type": g["type"],
            "answer": ans.answer,
            "gold_answer": g["answer"],
            "faithful": v.faithful,
            "unsupported": " | ".join(v.unsupported_claims),
            "agree": ""
        })

        print(
            "PASS" if v.faithful else "FAIL",
            g["question"]
        )

    with open("judge_review.csv", "w",
              newline="", encoding="utf-8") as f:

        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(
        f"Faithful: {faithful}/{len(rows)} "
        "(written to judge_review.csv)"
    )
    print("Now read every row and fill in agree with yes or no.")


if __name__ == "__main__":
    main()
