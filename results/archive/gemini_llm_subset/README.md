# Archived: Gemini LLM-stage results (80-question subset)

What these are: the first real LLM runs of this harness (Dec 2026), with
`gemini-3.5-flash-lite` as generator, query rewriter **and** judge, on the fixed seeded
80-question `data/golden/llm_subset.jsonl` (14 hard + 46 other answerable + 20 unanswerable).

* `runs/` - per-question Parquet + summary for L4, L5 HyDE, L6a, L6b on the subset
  (L5 multi-query stopped at the free-tier daily quota at 70/80 questions and was never saved).
* `REPORT.md`, `hypotheses_llm_subset.json`, `judge_validation.json` - the report,
  H1-H5 stats and partial judge validation as committed at that time.
* `human_labels_template_gemini.csv` - the labelling sheet built from the Gemini L6a run.

Why archived (not deleted): the LLM stage was rerun on the **full** test split
(150 answerable + 20 unanswerable) with OpenAI `gpt-5.4-mini` for generation and query
rewriting and the TypeSafe Jev decision model (`jev-1.13.0`) as the judge. That removes
the free-tier limits that forced the subset, and it removes self-grading (Gemini judged
Gemini's own answers). The numbers here are kept for reference only; they are not comparable
one-to-one with the new runs (different questions, generator and judge).
