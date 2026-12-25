# RAG Evaluation Assignment #06

**Project:** Evaluating Retrieval-Augmented Generation (RAG)  
**Author:** Farrukh Akram  
**Repository:** [Evaluate-RAG-Assignment-06](https://github.com/furrukhakram/Evaluate-RAG-Assignment-06)

## 1. Project Overview

This project evaluates a Retrieval-Augmented Generation (RAG) system using a small collection of company policy and HR documents.

The main objective is to compare two retrieval approaches, measure retrieval performance using Recall@5, and evaluate answer faithfulness using an LLM judge and human review.

## 2. Project Objectives

- Create a set of 20 Golden Questions with expected answers and source chunk IDs.
- Cover five question types: direct, paraphrase, exact term, multi-part, and must-refuse.
- Implement and compare two retrieval versions.
- Measure Recall@5 in normal and strict modes.
- Evaluate answer faithfulness and manually review the judge's decisions.
- Record experiments and document the results.

## 3. Technologies Used

- Python 3.12
- UV package manager
- Sentence Transformers (`all-MiniLM-L6-v2`)
- NumPy
- BM25 (`rank-bm25`)
- Google Gemini API
- Pydantic
- JSON and CSV

## 4. Project Structure

```text
Evaluate_RAG_Assignment#06/
│
├── docs/
│   ├── hr_forms.md
│   ├── refund_policy.md
│   └── shipping_policy.md
│
├── .gitignore
├── chunks.py
├── eval_recall.py
├── experiments.csv
├── golden.json
├── judge.py
├── judge_review.csv
├── llm.py
├── log_run.py
├── pyproject.toml
├── retrievers.py
├── REPORT.md
├── README.md
└── uv.lock
```

### Main Files

| File | Purpose |
|---|---|
| `docs/` | Contains the source documents used by the RAG system. |
| `chunks.py` | Loads documents and splits them into chunks. |
| `golden.json` | Stores 20 evaluation questions, expected answers, and source IDs. |
| `retrievers.py` | Implements vector-only and hybrid retrieval. |
| `eval_recall.py` | Measures Recall@5. |
| `llm.py` | Handles Gemini API calls and answer generation. |
| `judge.py` | Evaluates answer faithfulness using an LLM judge. |
| `judge_review.csv` | Stores judge results and human review decisions. |
| `log_run.py` | Records experiment results. |
| `experiments.csv` | Tracks V0 and V1 experiment results. |
| `REPORT.md` | Contains the detailed assignment report. |

## 5. Retrieval Approaches

### V0 — Baseline Retrieval

Uses vector similarity search with Sentence Transformers to retrieve relevant document chunks.

### V1 — Hybrid Retrieval

Combines vector similarity search and BM25 keyword search using Reciprocal Rank Fusion (RRF).

The purpose of V1 is to test whether combining semantic and keyword retrieval improves retrieval performance.

## 6. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/furrukhakram/Evaluate-RAG-Assignment-06.git
```

Navigate to the project directory:

```bash
cd Evaluate-RAG-Assignment-06
```

Install dependencies:

```bash
uv sync
```

Create a `.env` file in the project root and add your Gemini API key using the environment variable name expected by `llm.py`.

**Important:** Never upload your `.env` file or expose your API key on GitHub.

## 7. Running the Evaluation

Run the normal Recall@5 evaluation:

```bash
uv run eval_recall.py
```

Run strict Recall@5 evaluation:

```bash
uv run eval_recall.py -k 5 --strict
```

Run the faithfulness evaluation on all 20 questions using V1:

```bash
uv run judge.py --version v1 -n 20 -k 5
```

The judge results are saved in `judge_review.csv`. Review the results manually and fill in the `agree` column.

## 8. Evaluation Results

### Recall@5 Comparison

| Retrieval Version | Normal Recall@5 | Strict Recall@5 |
|---|---:|---:|
| V0 — Vector Only | 1.00 (100%) | 1.00 (100%) |
| V1 — Hybrid | 1.00 (100%) | 1.00 (100%) |

Both versions retrieved all expected source chunks for the 16 answerable questions.

The four must-refuse questions were excluded from Recall@5 because they have no expected source chunks.

### Faithfulness Evaluation

- Total questions evaluated: 20
- LLM judge marked faithful: 19
- LLM judge marked unfaithful: 1
- Human agreement with judge verdicts: 19
- Human disagreement with judge verdicts: 1

Human review identified one false negative: the judge incorrectly marked a supported statement about refundable shipping charges as unsupported.

## 9. Key Observations

- Both retrieval versions achieved 100% Recall@5.
- Hybrid retrieval introduced BM25 keyword search and RRF fusion.
- V1 did not improve Recall@5 over V0 on this small dataset.
- The LLM judge made one incorrect decision, demonstrating the importance of human review.
- More diverse documents and a larger evaluation dataset would help provide a stronger comparison.

## 10. Conclusion

This assignment demonstrates how to evaluate a RAG retrieval system using Golden Questions, Recall@5, LLM-based faithfulness evaluation, and human review.

Although V1 introduced hybrid retrieval, it did not produce a measurable Recall@5 improvement over the V0 baseline on the current dataset.

The experiment also highlights that LLM judges are not always reliable and that human verification is important when evaluating RAG systems.

For detailed methodology, experiment records, and analysis, see [REPORT.md](REPORT.md).