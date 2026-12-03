# Astrelik Research Lab

English · [Русский](README.ru.md)

A non-commercial research lab studying language-model training, data, memory, evaluation, and computational resources through reproducible comparisons with clearly stated limits.

## Research

| Study | Area | Status |
|---|---|---|
| [AR-1 — Training-data sampling: files or windows](studies/training/AR-1-data-sampling/README.md) | Training and data | Completed, scoped comparison across three seeds |
| [AR-2 — Fact-order augmentation](studies/memory/AR-2-fact-order/README.md) | Memory and robustness | Completed scoped comparison |
| [AR-3 — kNN memory: accuracy and changed facts](studies/memory/AR-3-knn-memory/README.md) | Memory and evaluation | Completed ordinary and paired comparison across three seeds |
| [AR-4 — Local regression protection](studies/training/AR-4-local-regression/README.md) | Training and retention | Completed local-step study with CPU reproduction |
| [AR-5 — Identifier diversity and argument binding](studies/training/AR-5-variable-binding/README.md) | Training and code generalization | Completed matched fine-tuning comparison; primary and post-hoc results separated |
| [AR-6 — Stale kNN memory and probability gates](studies/memory/AR-6-knn-stale-memory/README.md) | Memory and evaluation | Completed controlled comparison across three seeds; saved-trace analysis |
| [AR-7 — Repeating a layer in a pretrained language model](studies/inference/AR-7-layer-recurrence/README.md) | Inference and model architecture | Exploratory paired study across two models; three seeds per task |
| [AR-7 continuation — Recurrence under a time ceiling](studies/inference/AR-7-compute-budget/README.md) | Inference and evaluation | Two models, 16 tasks and two seeds; time-ceiling comparison |
| [AR-8 — Fact versions and memory](studies/memory/AR-8-record-versioning/README.md) | Memory and evaluation | Structured replay and small model-based comparison |
| [AR-9 — Fact retrieval in long dialogue memory](studies/memory/AR-9-memory-retrieval/README.md) | Memory and retrieval | Controlled 128/256-message comparison; BM25 and hierarchical Qwen |

Study reports are currently written in Russian. Each report presents its question, method, results, limitations, and available reproduction materials. Negative results are retained; releasing an improved model is not a requirement for a useful study.

## AI assistance

AI assists with code, checks, analysis, and writing. Measurements come from actual runs; AI assistance does not itself establish correctness. Each study describes its checks and limitations.

## Licensing and attribution

Original research text, figures, and published measurement materials are licensed under [CC BY 4.0](LICENSE), to the extent we hold the relevant rights. Sharing and adaptation, including commercial reuse, are permitted with appropriate attribution, a license link, and an indication of changes.

Original software in `code/` directories, including tests and dependency files, is licensed under [MIT](LICENSE-CODE). Retain its copyright and license notices when reusing it. Third-party materials and dependencies retain their own licenses. These licenses do not relicense external source corpora or model weights, or create exclusive rights over individual facts.

Suggested attribution: **Astrelik Research Lab (2026). AR-1 — Training-data sampling: files or windows.** Include a link to the study, CC BY 4.0, and an indication of your changes, if any.
