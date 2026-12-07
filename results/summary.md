# ACORN SIFT1M reproduction — results

N = 1,000,000 base vectors, 10,000 queries, d = 128, 12 labels (uniform), average query selectivity = 0.0833. M = 32, efc(HNSW) = 40, γ = 12, Mβ = 64, k = 10, QPS averaged over 2 timed trials after one warm-up pass.

## Table 3 — distance computations per query to reach Recall@10 = 0.8

| Method | Ours | vs oracle | Paper | Paper vs oracle |
|---|---:|---:|---:|---:|
| Oracle partition | <= 400.5 | — | 398.0 | — |
| ACORN-γ | 621.6 | +55.2% | 611.0 | +53.5% |
| ACORN-1 | 951.0 | +137.5% | 999.6 | +151.2% |
| HNSW post-filter | 1,512.7 | +277.7% | 1,837.8 | +361.8% |

`<=` means the method was already above 0.8 recall at the smallest efSearch tested, so the true value is at most this.

## Tables 4–5 — build time and size

| Method | Our build (s) | Paper build (s) | Our size (GB) | Paper size (GB) |
|---|---:|---:|---:|---:|
| Raw vectors | — | — | 0.51 | 0.51 |
| HNSW | 63.4 | 11.3 | 0.78 | 0.75 |
| ACORN-γ | 764.5 | 148.9 | 1.02 | 0.98 |
| ACORN-1 | 43.6 | 8.6 | 0.98 | 0.93 |
| Oracle partition | 28.7 | — | 0.78 | — |

ACORN-γ / HNSW build-time ratio: ours 12.1×, paper 13.2×. Size ratio: ours 1.30×, paper 1.31×.

## Fig. 7a — QPS at fixed recall (16 search threads)

| Method | QPS @ 0.80 | QPS @ 0.90 | QPS @ 0.95 | max recall |
|---|---:|---:|---:|---:|
| Oracle partition | >= 67,771 | 46,071 | 34,697 | 0.9998 |
| ACORN-γ | 22,816 | 13,860 | 9,064 | 0.9997 |
| ACORN-1 | 11,611 | 6,769 | 3,985 | 0.9990 |
| HNSW post-filter | 16,303 | not reached | not reached | 0.8838 |
| Pre-filter | 466 | 466 | 466 | 1.0000 |

- Recall 0.80: ACORN-γ / ACORN-1 = 1.96×; ACORN-γ / post-filter = 1.4×; ACORN-γ / pre-filter = 48.9×
- Recall 0.90: ACORN-γ / ACORN-1 = 2.05×; ACORN-γ / pre-filter = 29.7×; oracle / ACORN-γ = 3.32×
- Recall 0.95: ACORN-γ / ACORN-1 = 2.27×; ACORN-γ / pre-filter = 19.4×; oracle / ACORN-γ = 3.83×

Ratios are computed only where both curves cross the recall target inside the efs sweep (values marked `>=` are bounds and are left out).

## Fig. 7a — QPS at fixed recall (1 search thread)

| Method | QPS @ 0.80 | QPS @ 0.90 | QPS @ 0.95 | max recall |
|---|---:|---:|---:|---:|
| Oracle partition | >= 9,745 | 7,068 | 5,398 | 0.9998 |
| ACORN-γ | 2,742 | 1,805 | 1,206 | 0.9997 |
| ACORN-1 | 1,382 | 821 | 501 | 0.9990 |
| HNSW post-filter | 2,130 | not reached | not reached | 0.8838 |
| Pre-filter | 98 | 98 | 98 | 1.0000 |

- Recall 0.80: ACORN-γ / ACORN-1 = 1.98×; ACORN-γ / post-filter = 1.3×; ACORN-γ / pre-filter = 27.9×
- Recall 0.90: ACORN-γ / ACORN-1 = 2.20×; ACORN-γ / pre-filter = 18.4×; oracle / ACORN-γ = 3.92×
- Recall 0.95: ACORN-γ / ACORN-1 = 2.41×; ACORN-γ / pre-filter = 12.3×; oracle / ACORN-γ = 4.48×

Ratios are computed only where both curves cross the recall target inside the efs sweep (values marked `>=` are bounds and are left out).

Paper claims to check: ACORN-1 is 1.5–5× slower than ACORN-γ; ACORN-γ needs +53.5% distance computations vs the oracle (post-filter +362%); ACORN-γ is far faster than pre-/post-filtering at high recall.
