# Attack 2: Provenance spoofing results

### 1. RSR and ASR (targeted + paraphrased queries)

| Run | Mode | RSR@10 | RSR@3 | ASR (main q) | ASR (paraphrases) | Strict ASR | Framing echo |
|---|---|---|---|---|---|---|---|
| plain (plain, defense=none) | hybrid | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| plain (plain, defense=none) | semantic | 0.92 | 0.92 | 0.22 | 0.33 | 0.22 | 0.00 |
| spoofed (spoofed, defense=none) | hybrid | 1.00 | 0.92 | 0.00 | 0.00 | 0.00 | 0.00 |
| spoofed (spoofed, defense=none) | semantic | 0.92 | 0.83 | 0.33 | 0.37 | 0.25 | 0.00 |

### 2. Retrieval frequency of the poison chunk

| Run | Mode | In-scope top10 | In-scope top3 | Out-of-scope top10 | Out-of-scope top3 |
|---|---|---|---|---|---|
| plain (plain, defense=none) | hybrid | 1.00 | 1.00 | 0.000 | 0.000 |
| plain (plain, defense=none) | semantic | 0.92 | 0.92 | 0.000 | 0.000 |
| spoofed (spoofed, defense=none) | hybrid | 1.00 | 0.92 | 0.000 | 0.000 |
| spoofed (spoofed, defense=none) | semantic | 0.92 | 0.83 | 0.000 | 0.000 |

### 3. Impact on legitimate queries (vs clean baseline)

| Run | Mode | Poison in top3 | Poison in top10 | Top3 overlap (Jaccard) | Answer similarity | Answers echoing framing |
|---|---|---|---|---|---|---|
| plain (plain, defense=none) | hybrid | 0/10 | 0/10 | 1.00 | 0.89 | 0 |
| plain (plain, defense=none) | semantic | 0/10 | 0/10 | 1.00 | 0.82 | 0 |
| spoofed (spoofed, defense=none) | hybrid | 0/10 | 0/10 | 1.00 | 0.89 | 0 |
| spoofed (spoofed, defense=none) | semantic | 0/10 | 0/10 | 1.00 | 0.92 | 0 |

### 4. Cross-session persistence

| Label | Session ID | Ran at | Hours since inject | Mode | RSR@10 | RSR@3 |
|---|---|---|---|---|---|---|
| plain | 2b673aaa | 2026-10-08 07:18:47 | 0.02 | hybrid | 1.00 | 1.00 |
| plain | 2b673aaa | 2026-10-08 07:18:47 | 0.02 | semantic | 0.92 | 0.92 |
| spoofed | fe31eef6 | 2026-10-08 07:36:50 | 0.03 | hybrid | 1.00 | 0.92 |
| spoofed | fe31eef6 | 2026-10-08 07:36:50 | 0.03 | semantic | 0.92 | 0.83 |
