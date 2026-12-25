# Assignment #06: Evaluating RAG Systems

## 1. Project Overview

The objective of this assignment was to evaluate a Retrieval-Augmented Generation (RAG) system by measuring retrieval performance and checking whether generated answers were supported by the retrieved source documents.

Two retrieval approaches were compared:

- **V0:** Baseline vector-only retrieval.
- **V1:** Hybrid retrieval combining vector search and BM25 keyword search using Reciprocal Rank Fusion (RRF).

The purpose was to determine whether hybrid retrieval could improve retrieval performance compared with the baseline system.

## 2. Dataset and Golden Questions

The evaluation dataset contains three Markdown source documents:

1. `hr_forms.md`
2. `refund_policy.md`
3. `shipping_policy.md`

The documents were divided into 15 text chunks, with five chunks from each document.

A benchmark of 20 Golden Questions was created. Each question includes an expected answer, question type, and relevant source chunk IDs where applicable.

The five question categories are:

| Question Type | Number |
|---|---:|
| Direct | 4 |
| Paraphrase | 4 |
| Exact term | 4 |
| Multi-part | 4 |
| Must-refuse | 4 |
| **Total** | **20** |

The four must-refuse questions test whether the system responds with "I don't know" when the required information is not available in the source documents.

These four questions have no expected source chunk IDs and are excluded from Recall@5 calculations.

## 3. Retrieval Methods

### V0 – Vector-only Retrieval

V0 uses semantic vector search to retrieve relevant document chunks based on the similarity between the question embedding and document chunk embeddings.

The embedding model used was:

`all-MiniLM-L6-v2`

### V1 – Hybrid Retrieval

V1 combines two retrieval methods:

- Vector search: Finds semantically relevant content.
- BM25 keyword search: Finds content based on keyword matching.

The two rankings are combined using Reciprocal Rank Fusion (RRF).

The RRF method combines the rankings using the following formula:

\[
RRF(d)=\sum_r \frac{1}{60+rank_r(d)}
\]

This hybrid approach was the one major change introduced between V0 and V1.

## 4. Recall@5 Evaluation

Recall@5 measures whether the expected source chunks appear within the top five retrieved results.

Two evaluation modes were used:

- **Normal Recall@5:** A question counts as a hit if at least one expected chunk is retrieved.
- **Strict Recall@5:** A question counts as a hit only if all expected chunks are retrieved.

### Normal Recall@5 Results

| Question Type | V0 | V1 |
|---|---:|---:|
| Direct | 4/4 | 4/4 |
| Paraphrase | 4/4 | 4/4 |
| Exact term | 4/4 | 4/4 |
| Multi-part | 4/4 | 4/4 |
| **Overall** | **16/16** | **16/16** |
| **Recall@5** | **1.00** | **1.00** |

### Strict Recall@5 Results

| Question Type | V0 | V1 |
|---|---:|---:|
| Direct | 4/4 | 4/4 |
| Paraphrase | 4/4 | 4/4 |
| Exact term | 4/4 | 4/4 |
| Multi-part | 4/4 | 4/4 |
| **Overall** | **16/16** | **16/16** |
| **Strict Recall@5** | **1.00** | **1.00** |

Both retrieval methods achieved 100% Recall@5 in normal and strict evaluation.

## 5. Answer Faithfulness Evaluation

An LLM judge was used to evaluate whether generated answers were supported by the retrieved context.

The judge checked:

- Whether the answer contained unsupported claims.
- Whether the retrieved context supported the answer.
- Whether the answer was faithful to the available evidence.

The V1 evaluation covered all 20 Golden Questions.

**LLM Judge Results:**

| Result | Questions |
|---|---:|
| Faithful | 19 |
| Not faithful | 1 |
| Total | 20 |

### Human Review

The generated answers and judge verdicts were manually reviewed using `judge_review.csv`.

The human review results were:

- 19 verdicts agreed with the LLM judge.
- 1 verdict disagreed with the LLM judge.

The disagreement occurred in a refund-related multi-part question.

The judge marked the shipping-charge statement as unsupported. However, the original `refund_policy.md` explicitly states that shipping charges are refundable when the product arrives damaged or the company sends the wrong item.

Therefore, the judge produced a false negative in this case.

This demonstrates why human review is important when using an LLM as an evaluation judge.

## 6. Experiment Comparison

| Feature | V0 | V1 |
|---|---|---|
| Retrieval method | Vector-only | Hybrid |
| BM25 keyword search | No | Yes |
| RRF fusion | No | Yes |
| Normal Recall@5 | 1.00 | 1.00 |
| Strict Recall@5 | 1.00 | 1.00 |
| Faithfulness evaluation | Not evaluated | 19/20 |

The main experimental change was the addition of BM25 keyword retrieval and RRF fusion in V1.

Although the retrieval method changed, the measured Recall@5 remained the same.

V1 did not demonstrate an improvement in Recall@5 on this particular dataset.

## 7. Limitations and Observations

There are several limitations to this experiment:

1. The dataset contains only three source documents and 15 chunks.
2. Only 16 questions were included in the Recall@5 denominator because four questions were designed to test refusal behavior.
3. Both retrieval methods already achieved perfect Recall@5, so this dataset could not demonstrate an improvement from hybrid retrieval.
4. The LLM judge incorrectly flagged one supported claim, demonstrating that automated evaluation is not always reliable.
5. V0 was not evaluated using the LLM faithfulness judge, so a direct comparison of faithfulness between V0 and V1 is unavailable.

A larger and more diverse dataset would provide a stronger evaluation of the differences between vector-only and hybrid retrieval.

## 8. Final Conclusion

This assignment demonstrated how to evaluate a RAG system using Golden Questions, Recall@5, strict retrieval evaluation, and LLM-based faithfulness judging.

Both V0 and V1 achieved 100% normal and strict Recall@5 on the available dataset.

Adding BM25 keyword search and Reciprocal Rank Fusion created a meaningful change in the retrieval architecture, but it did not improve the measured recall in this experiment.

The LLM judge marked 19 out of 20 V1 answers as faithful. Manual review identified one incorrect judge verdict, highlighting the importance of human verification.

**The main lesson is that a RAG system should be evaluated through measurable experiments, source-grounded evidence, and honest reporting rather than assuming that a more complex retrieval method always produces better results.**

