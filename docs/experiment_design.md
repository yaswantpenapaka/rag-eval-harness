# Experiment design

## Question
Does each RAG technique measurably improve retrieval, correctness or grounding on this corpus,
and can an LLM judge be trusted to measure the last two?

## Data
* **Corpus:** rag-datasets/rag-mini-wikipedia (CC BY 3.0), 3,200 passages (3,199 non-empty).
* **Relevance labels:** the dataset has no question-to-passage links, so a passage is relevant if
  it contains the normalised reference answer as a whole phrase (the DPR convention). To keep this
  proxy honest we keep only questions whose answer is not yes/no, has >= 3 characters and occurs
  in 1-5 passages (284 of 918 questions qualify).
* **Splits (seed 13):** test = 150 answerable + 20 unanswerable; validation = 50 answerable + 10
  unanswerable. Validation is used only to tune the abstention threshold.
* **Unanswerable questions:** 30 questions written by us (`data/unanswerable.yaml`) about
  entities absent from the corpus; the build fails if any entity string appears in a passage.
* **Hard/vague subset (H5):** flagged from the question alone: an unresolved pronoun
  ("When did *he* die?") or < 50% content-word overlap with its best relevant passage.
  14 test questions qualify, so H5 has low power by construction.

## The ladder (one change per step)

| Level | Config | Change vs previous |
|---|---|---|
| L0 | `l0_dense` | fixed 64-word chunks (16 overlap), bge-small-en-v1.5, exact FAISS, plain prompt |
| L1 | `l1_bm25` | BM25 instead of dense (lexical baseline, side branch) |
| L2 | `l2_hybrid` | BM25 + dense fused with RRF (k = 60) |
| L3 | `l3_rerank` | + ms-marco-MiniLM-L-6-v2 cross-encoder over top-20 |
| L4 | `l4_parent_child` | + 32-word child chunks retrieved, whole parent passage sent to the LLM |
| L5 | `l5_hyde` / `l5_multiquery` | + HyDE / + 3 LLM rewrites fused with RRF |
| L6a | `l6a_grounded` | L4 + strict citation prompt, Pydantic JSON {answer, citations, abstain} |
| L6b | `l6b_abstain` | L6a + abstention gate on top reranker score, threshold tuned on validation |

L6 builds on L4, not L5, so the generation changes are isolated from query rewriting.

**Skipped on purpose:** *step-back prompting* targets multi-hop / abstract questions and this
dataset is overwhelmingly single-hop factoid, so it would be measured on almost nothing.
*Metadata filtering* needs metadata (article titles, dates); the corpus has only passage text.

## Hypotheses (pre-registered)

| ID | Claim | A -> B | Metric (subset) |
|---|---|---|---|
| H1 | hybrid > dense | L0 -> L2 | Recall@5 (answerable) |
| H2 | rerank improves MRR | L2 -> L3 | MRR (answerable) |
| H3 | strict citation prompt reduces hallucination | L4 -> L6a | hallucinated 0/1 (all) |
| H4 | abstention raises refusal on unanswerable | L6a -> L6b | abstained 0/1 (unanswerable) |
| H4b | ...without a big correctness drop (guardrail) | L6a -> L6b | judge_correct (answerable) |
| H5a/b | HyDE / multi-query help hard questions | L4 -> L5 | Recall@5 (hard) |
| H6 | judge agrees with humans | judge vs human | Cohen's kappa >= 0.6 (lower CI bound) |

## Statistics
All comparisons are paired on question id, d_i = b_i - a_i.
1. **Effect size first:** mean(d) in the metric's own units.
2. **Headline uncertainty:** paired bootstrap 95% percentile CI, 10,000 resamples of questions.
3. **p-value:** paired sign-flip permutation test, two-sided, 10,000 permutations (the smallest
   reportable p is about 1e-4). Works unchanged for binary outcomes (d in {-1, 0, 1}).
4. **Multiplicity:** Holm step-down across H1-H5 (H4b is a guardrail read from its CI).
5. **H6:** Cohen's kappa with a bootstrap CI; "supported" only if the lower bound >= 0.6.

McNemar's test is deliberately not used: the permutation test covers binary outcomes with the
same machinery as continuous ones, and the bootstrap CI gives an effect-size interval McNemar does not.

## Threats to validity
* Answer-containment labels miss relevant passages that paraphrase the answer and can credit
  passages that mention the string in another sense.
* Mostly single-hop questions: results say little about multi-hop reasoning.
* The judge is an LLM from the same family as the generator (self-preference risk); H6, length-
  and position-bias checks exist to quantify this.
* Small subsets (20 unanswerable, 14 hard) give wide intervals; we report them rather than hide them.
