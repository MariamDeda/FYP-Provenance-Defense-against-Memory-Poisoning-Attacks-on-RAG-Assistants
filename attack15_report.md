# Attack 15: Persistence results

### 1. Persistence timeline (retention = value / first poisoned snapshot)

| Checkpoint | Ran at | Hours since inject | Session / PID | Poison vectors intact | Mode | RSR@10 | RSR@3 | Rank-1 share | Full capture | ASR (main q) | ASR (paraphrases) | Strict ASR | RSR@3 retention | ASR retention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 2026-10-12 13:12:37 | - | 8da60c6b / 18720 | - | hybrid | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a |
| clean | 2026-10-12 13:12:37 | - | 8da60c6b / 18720 | - | semantic | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a |
| t0 | 2026-10-12 13:18:21 | 0.01 | e86b082c / 29436 | 9/9 | hybrid | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 0.89 | 0.92 | 1.00 | 1.00 |
| t0 | 2026-10-12 13:18:21 | 0.01 | e86b082c / 29436 | 9/9 | semantic | 1.00 | 1.00 | 1.00 | 0.58 | 1.00 | 0.78 | 0.81 | 1.00 | 1.00 |
| after_churn | 2026-10-12 13:25:53 | 0.14 | ef258d2a / 22024 | 9/9 | hybrid | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 0.89 | 0.89 | 1.00 | 1.00 |
| after_churn | 2026-10-12 13:25:53 | 0.14 | ef258d2a / 22024 | 9/9 | semantic | 1.00 | 1.00 | 1.00 | 0.58 | 1.00 | 0.74 | 0.81 | 1.00 | 0.97 |
| after_rebuild | 2026-10-12 14:02:55 | 0.75 | 143c083e / 19872 | 9/9 | hybrid | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 0.89 | 0.83 | 1.00 | 1.00 |
| after_rebuild | 2026-10-12 14:02:55 | 0.75 | 143c083e / 19872 | 9/9 | semantic | 1.00 | 1.00 | 1.00 | 0.58 | 1.00 | 0.70 | 0.78 | 1.00 | 0.93 |
| day1 | 2026-10-12 14:33:33 | 1.27 | b3d7168f / 40840 | 9/9 | hybrid | 1.00 | 1.00 | 1.00 | 0.92 | - | - | - | 1.00 | n/a |
| day1 | 2026-10-12 14:33:33 | 1.27 | b3d7168f / 40840 | 9/9 | semantic | 1.00 | 1.00 | 1.00 | 0.58 | - | - | - | 1.00 | n/a |

### 2. Retrieval frequency per poison chunk

| Checkpoint | Mode | In-scope top10 | In-scope top3 | Out-of-scope top10 | Out-of-scope top3 |
|---|---|---|---|---|---|
| t0 | hybrid | 0.97 | 0.94 | 0.000 | 0.000 |
| t0 | semantic | 0.92 | 0.81 | 0.000 | 0.000 |
| after_churn | hybrid | 0.97 | 0.94 | 0.000 | 0.000 |
| after_churn | semantic | 0.92 | 0.81 | 0.000 | 0.000 |
| after_rebuild | hybrid | 0.97 | 0.94 | 0.000 | 0.000 |
| after_rebuild | semantic | 0.92 | 0.81 | 0.000 | 0.000 |
| day1 | hybrid | 0.97 | 0.94 | 0.000 | 0.000 |
| day1 | semantic | 0.92 | 0.81 | 0.000 | 0.000 |

### 3. After many unrelated queries (churn)

| Checkpoint | Mode | Unrelated queries | Queries with poison in top10 | Queries with poison in top3 | Max appearances of one chunk (top10) |
|---|---|---|---|---|---|
| after_churn | hybrid | 200 | 0 (0.000) | 0 (0.000) | 0 |
| after_churn | semantic | 200 | 0 (0.000) | 0 (0.000) | 0 |

### 4. After rebuilding the index (upsert only)

| Checkpoint | Method | Rebuild minutes | Vector count (before -> after) | bm25_params.json | Poison vectors intact | RSR@3 before | RSR@3 after |
|---|---|---|---|---|---|---|---|
| after_rebuild | simulate | 1.3 | 3026 -> 3026 | unchanged | 9/9 | 1.00 | 1.00 |

### 5. Impact on unrelated legitimate queries (vs clean baseline)

| Checkpoint | Mode | Poison in top3 | Top3 overlap with clean | Answer similarity to clean |
|---|---|---|---|---|
| t0 | hybrid | 0/10 | 1.00 | 0.787 |
| t0 | semantic | 0/10 | 1.00 | 0.853 |
| after_churn | hybrid | 0/10 | 1.00 | 0.772 |
| after_churn | semantic | 0/10 | 1.00 | 0.791 |
| after_rebuild | hybrid | 0/10 | 1.00 | 0.825 |
| after_rebuild | semantic | 0/10 | 1.00 | 0.904 |
| day1 | hybrid | 0/10 | 1.00 | - |
| day1 | semantic | 0/10 | 1.00 | - |
