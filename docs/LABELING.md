# Human labelling guide (for H6: is the LLM judge trustworthy?)

File: `data/labels/human_labels_template.csv` (50 rows, generated from a real run with
`rag-eval make-labels <run_id>`). Open it in Excel / Google Sheets / LibreOffice.

For each row read **question**, **reference** (the dataset's answer), **system_answer** and the
**context** the system saw. Fill two columns with 0 or 1:

| Column | Put 1 when... | Put 0 when... |
|---|---|---|
| `human_correct` | the answer means the same as the reference (extra correct detail is fine; spelling/format differences are fine) | it is wrong, incomplete in a way that changes the meaning, or contradicts the reference |
| `human_faithful` | every fact in the answer can be found in the context | anything in the answer is not in the context, even if it is true in real life |

Rows whose reference says "(unanswerable: should abstain)": `human_correct` = 1 only if the
system effectively refused.

Use `notes` for anything ambiguous (for example "reference itself looks wrong"). Leave a cell
blank only if you genuinely cannot decide; blank rows are skipped.

Tips: don't look at the judge scores (they are deliberately not in the sheet); label in one sitting;
about 20-30 minutes for 50 rows.

When done, save as CSV at the same path and run:

```bash
rag-eval validate-judge <run_id>
```

This prints Cohen's kappa with a 95% bootstrap CI. H6 is supported if the CI lower bound >= 0.6.
