# Result files

| File | One row per | Main columns |
|---|---|---|
| `stepA_results.csv` | setting (100) | `coalition_c`, `code_length_m`, `erase_rate`, `strategy`, `catch_rate`, `false_accusation_rate` (300 trials each; 2,005 − c innocent users per trial) |
| `stepB1v2_capacity.csv` | paper | marks per layer and per 1,000 words |
| `stepB1v2_fidelity.csv` | paper | GPT-2 perplexity before and after marking |
| `stepB2v2_survival.csv` | paper × paragraph × condition × layer | `marks`, `kept` (read correctly), `flipped` (read wrongly), `erased` (not found) |
| `stepC_results.csv` | review (first run, 1.5B model) | `condition`, `paper`, `copy`, `canary`, `detected_full` (surname and year found) |
| `stepC2_probe.csv` | review (probe) | `model`, `placement`, `wording`, `detected_full`, `mentions_note` |
| `stepC3_results.csv` | review (full test, 7B model) | as above plus `other_canaries_found`, `attributed_correctly` |
| `stepD_results.csv` | log document | `leak` type, `true_copy`, `manuscript_detected`, `attributed_copy`, `copy_scores` (copy:matches) |
| `*_reviews.json` | review text | `condition → "paper|copy" → generated review` |

Condition names in the code and in the paper:

| Code | Paper |
|---|---|
| `verbatim` | Plain copy |
| `unicode_normalized` | Unicode normalization (NFKC) |
| `light` / `medium` / `heavy` | Light AI edit / AI paraphrase / Full AI rewrite |
| `review` / `defended` / `post_edited` / `rewritten` / `control` | rows of Table 4 |
| `full`, `section`, `three_paras`, `one_para`, `full_nfkc`, `original`, `unrelated` | rows of Table 5 |
