# Reproducing ACORN on SIFT1M (Project 2)

Reproduction of the SIFT1M experiment of **ACORN: Performant and Predicate-Agnostic Search Over
Vector Embeddings and Structured Data** (Patel et al., SIGMOD 2024): Figure 7a (Recall@10 vs QPS),
Table 3 (distance computations to reach Recall@10 = 0.8) and the SIFT1M columns of Tables 4–5
(build time and index size).

## Layout

| Path | What it is |
|---|---|
| `ACORN/` | Official ACORN code (github.com/stanford-futuredata/ACORN, commit `c259f11`), unmodified; a git submodule |
| `src/bench_sift1m.cpp` | Our benchmark driver: builds all indexes, runs every method, writes CSVs |
| `docker/Dockerfile` | Ubuntu 22.04 build environment (FAISS 1.7.3-era toolchain, OpenBLAS, AVX2) |
| `scripts/analyze.py` | Makes the figures and `results/summary.md` from the CSVs |
| `data/sift/` | ANN_SIFT1M from IRISA (`sift_base.fvecs`, `sift_query.fvecs`) |
| `results/` | `build.csv`, `search.csv`, `meta.json`, `run_log.txt`, `summary.md` |
| `figures/` | Output figures (+ `paper_fig7a_sift1m.png`, the paper's figure, for comparison) |

## How to run

```bash
# 0. clone with the ACORN submodule
git clone --recursive https://github.com/AbhishekKVishal/acorn_replication.git && cd acorn_replication

# 1. data (≈160 MB)
curl -o data/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar -xzf data/sift.tar.gz -C data

# 2. build the image (≈5 min)
docker build -f docker/Dockerfile -t acorn-sift1m .

# 3. run (≈2.9 h on an 8-core laptop: ~16 min builds, ~18 min 16-thread sweep, ~2.3 h 1-thread sweep).
#    On Git Bash prefix with MSYS_NO_PATHCONV=1
docker run --rm -v "$(pwd):/work" acorn-sift1m --threads=16,1 --trials=2 --out=/work/results

# 4. figures + summary tables (needs matplotlib)
python scripts/analyze.py
```

Quick smoke test: add `--n=100000 --nq=500 --efs=10,50,200,800 --trials=1 --out=/work/results_smoke`.

## Experimental setup (matches the paper unless noted)

| Setting | Paper | Here |
|---|---|---|
| Data | SIFT1M, 1M × 128, 10K queries | same |
| Attributes | random int 1–12 per base vector; query = exact match on a random value | same (uniform, seed 42/43); avg selectivity 0.083 |
| HNSW / oracle | M = 32, efc = 40 | same |
| ACORN-γ | M = 32, γ = 12, Mβ = 64 | same |
| ACORN-1 | M = 32, γ = 1, Mβ = 2M | same |
| efSearch sweep | 10 → 800 | 10, 20, 30, 40, 50, 60, 80, 100, 150, …, 800 (17 values) |
| Post-filter | HNSW search gathering K/s candidates, then filter | same (K/s ≈ 121) |
| Pre-filter | evaluate predicate, brute-force over passing rows | same (`faiss::knn_L2sqr_by_idx`) |
| Oracle partition | one HNSW per predicate value | same (12 HNSWs) |
| Metric | Recall@10 (ID overlap with exact filtered top-10) | same |
| QPS | mean of 50 trials | mean of 2 timed trials after 1 warm-up pass |
| Machine | AWS m5d.24xlarge, 96 vCPU | Ryzen 7 7840HS, 8 cores / 16 threads, Docker (WSL2) |

### Deviations worth stating in the report

1. **Hardware.** Absolute QPS and build times are not comparable to the paper. Compare *ratios between
   methods* and *distance computations* (hardware-independent). Search is reported for 16 threads
   (closest to the paper's multi-threaded setup) and 1 thread (cleanest per-query cost).
2. **ACORN's construction beam.** The released code sets ACORN's `efConstruction = M·γ` internally
   (384 for ACORN-γ, 32 for ACORN-1); we keep the released code's behaviour. HNSW and the oracle use efc = 40.
3. **Filter representation.** `IndexACORN::search` takes an `nq × N` byte map (10 GB for SIFT1M).
   Our driver calls `ACORN::hybrid_search` / `HNSW::search` directly, per query, with one shared
   1M-byte bitmap per label. The per-query search code is exactly the library's.
4. **No pre-filter fallback.** The released ACORN code has no selectivity-based fallback to pre-filtering;
   irrelevant here because every predicate has selectivity ≈ 1/12 = 1/γ.
5. **Not reproduced:** NHQ, Filtered-DiskANN and Milvus (separate code bases), and the Paper dataset.
6. **Lowest efSearch.** Search width can't go below k = 10, so methods that are already above 0.8 recall
   at efs = 10 get an upper bound (`<=`) in the Table 3 reproduction.
