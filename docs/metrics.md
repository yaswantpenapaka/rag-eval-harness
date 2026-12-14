# Metrics

## Retrieval (passage level, answerable questions)
| Metric | Definition |
|---|---|
| Recall@k (k = 3, 5, 10) | share of relevant passages in the top k unique passages |
| Hit@k | 1 if any relevant passage is in the top k |
| MRR | 1 / rank of the first relevant passage (0 if none in the ranked list) |
| nDCG@10 | binary-relevance nDCG |

## Answer correctness (vs reference)
| Metric | Notes |
|---|---|
| Exact match | SQuAD normalisation (lowercase, no punctuation/articles) |
| Contains-reference | normalised reference appears inside the answer; fairer for sentence answers |
| Token F1 | SQuAD token-overlap F1 |
| ROUGE-L | LCS-based F1, implemented in `metrics/answer.py` |
| Embedding cosine | bge-small cosine between answer and reference |
| BERTScore F1 | optional: `pip install -e ".[bertscore]"` |
| Judge correctness | rubric 1-5; **judge_correct** = score >= 4 |

## Grounding
| Metric | Notes |
|---|---|
| Claim support | judge splits the answer into atomic claims and marks each supported / unsupported by the context |
| Hallucinated (0/1) | at least one unsupported claim; an abstention counts as 0 |
| Judge faithfulness | rubric 1-5 |
| Citation validity | share of cited ids that were actually in the context (catches invented ids) |
| Citation support | lexical share of answer tokens found in the cited passages |

## Abstention
* **Refusal rate (unanswerable):** higher is better.
* **False refusal rate (answerable):** lower is better.
* Plain prompts have no abstain flag, so refusals are detected with a small phrase list
  ("not mentioned", "I don't know", ...).

## Judge validation
* **Human agreement (H6):** Cohen's kappa between judge_correct and human 0/1 labels, bootstrap CI.
* **Length bias:** Spearman correlation of judge score vs answer length, overall and within
  answers that contain the reference (a verbosity-loving judge shows a positive correlation even there).
* **Position bias:** pairwise judge on two systems' answers in both orders; order consistency and
  first-slot win rate (0.5 means no position preference).
* **Rerun consistency:** re-judge 30 answers with a cache-busting salt; exact agreement and kappa.

## Diagnostic reports
* **Misleading metric:** ROUGE-L >= 0.5 but judge <= 2 (lexical false positive), or token F1 < 0.2
  but judge >= 4 (lexical false negative, typically a correct paraphrase).
* **Failure analysis:** each question is bucketed as correct, retrieval miss (no relevant
  passage in the context), generation error (relevant passage present, answer wrong but
  supported), hallucination (unsupported claim), correct abstention, wrong abstention, or answered-unanswerable.
