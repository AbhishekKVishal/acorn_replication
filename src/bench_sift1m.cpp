// Reproduction of the ACORN (SIGMOD 2024) SIFT1M experiment.
//
// Methods compared (as in Fig. 7 / Table 3 / Tables 4-5 of the ACORN paper):
//   * ACORN-gamma      (M=32, gamma=12, M_beta=64)
//   * ACORN-1          (M=32, gamma=1,  M_beta=2M=64)
//   * HNSW post-filter (M=32, efc=40; searches K/s candidates, then filters)
//   * Pre-filter       (scan predicate -> brute-force distances over passing ids)
//   * Oracle partition (one HNSW per label value, M=32, efc=40)
//
// Workload: every base vector gets a uniform random label in 1..12; every query
// gets one uniform random label and asks for an exact match (selectivity ~1/12).
//
// The ACORN/HNSW graph searches are driven directly (ACORN::hybrid_search,
// HNSW::search) with one shared 1M-entry bitmap per label value, instead of the
// nq x N filter map that IndexACORN::search expects (that would be 10 GB here).
// The per-query work is identical to IndexACORN::search.

#include <faiss/IndexACORN.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/ACORN.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/HNSW.h>
#include <faiss/index_io.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>

using idx_t = faiss::idx_t;

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<float> fvecs_read(const std::string& path, size_t* d_out, size_t* n_out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    int d;
    if (fread(&d, sizeof(int), 1, f) != 1) { fprintf(stderr, "bad file %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t n = sz / ((d + 1) * 4);
    std::vector<float> raw(n * (d + 1));
    if (fread(raw.data(), sizeof(float), raw.size(), f) != raw.size()) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
    fclose(f);
    std::vector<float> out(n * d);
    for (size_t i = 0; i < n; i++)
        memcpy(out.data() + i * d, raw.data() + i * (d + 1) + 1, d * sizeof(float));
    *d_out = d;
    *n_out = n;
    return out;
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stoi(tok));
    return v;
}

static size_t index_bytes(const faiss::Index* idx, const std::string& tmp) {
    faiss::write_index(idx, tmp.c_str());
    struct stat st;
    size_t b = (stat(tmp.c_str(), &st) == 0) ? (size_t)st.st_size : 0;
    std::remove(tmp.c_str());
    return b;
}

struct Cfg {
    std::string data = "/work/data/sift";
    std::string out = "/work/results";
    std::vector<int> threads = {1, 16};
    std::vector<int> efs = {10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800};
    int trials = 3;
    int M = 32, efc = 40, gamma = 12, M_beta = 64, nlabels = 12, k = 10;
    size_t n_limit = 0, nq_limit = 0;
    int build_threads = 0;
    unsigned seed = 42;
    std::string tag = "";
};

int main(int argc, char** argv) {
    Cfg c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto eq = a.find('=');
        std::string key = a.substr(0, eq), val = eq == std::string::npos ? "" : a.substr(eq + 1);
        if (key == "--data") c.data = val;
        else if (key == "--out") c.out = val;
        else if (key == "--threads") c.threads = parse_list(val);
        else if (key == "--efs") c.efs = parse_list(val);
        else if (key == "--trials") c.trials = std::stoi(val);
        else if (key == "--gamma") c.gamma = std::stoi(val);
        else if (key == "--mbeta") c.M_beta = std::stoi(val);
        else if (key == "--n") c.n_limit = std::stoul(val);
        else if (key == "--nq") c.nq_limit = std::stoul(val);
        else if (key == "--build-threads") c.build_threads = std::stoi(val);
        else if (key == "--seed") c.seed = std::stoul(val);
        else if (key == "--tag") c.tag = val;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (c.build_threads <= 0) c.build_threads = omp_get_max_threads();
    const int k = c.k, L = c.nlabels;
    double T0 = now_s();
    auto log = [&](const char* fmt, auto... args) {
        printf("[%8.1f s] ", now_s() - T0);
        printf(fmt, args...);
        printf("\n");
        fflush(stdout);
    };

    // ---------------- data ----------------
    size_t d, N, d2, nq;
    std::vector<float> xb = fvecs_read(c.data + "/sift_base.fvecs", &d, &N);
    std::vector<float> xq = fvecs_read(c.data + "/sift_query.fvecs", &d2, &nq);
    if (c.n_limit && c.n_limit < N) { N = c.n_limit; xb.resize(N * d); }
    if (c.nq_limit && c.nq_limit < nq) { nq = c.nq_limit; xq.resize(nq * d); }
    log("loaded base %zu x %zu, queries %zu", N, d, nq);

    // ---------------- labels / predicates ----------------
    std::vector<int> meta(N), aq(nq);
    {
        std::mt19937 rb(c.seed), rq(c.seed + 1);
        std::uniform_int_distribution<int> U(1, L);
        for (auto& m : meta) m = U(rb);
        for (auto& a : aq) a = U(rq);
    }
    std::vector<std::vector<char>> bitmap(L + 1, std::vector<char>(N, 0));
    std::vector<std::vector<idx_t>> label_ids(L + 1);
    for (size_t i = 0; i < N; i++) { bitmap[meta[i]][i] = 1; label_ids[meta[i]].push_back(i); }
    std::vector<double> sel(L + 1, 0.0);
    double avg_sel = 0;
    for (int l = 1; l <= L; l++) sel[l] = (double)label_ids[l].size() / N;
    for (size_t q = 0; q < nq; q++) avg_sel += sel[aq[q]];
    avg_sel /= nq;
    log("labels assigned; avg query selectivity = %.4f", avg_sel);

    // ---------------- exact filtered ground truth ----------------
    std::vector<idx_t> gt(nq * k, -1);
    std::vector<std::vector<float>> part_vecs(L + 1);
    {
        omp_set_num_threads(c.build_threads);
        for (int l = 1; l <= L; l++) {
            auto& ids = label_ids[l];
            part_vecs[l].resize(ids.size() * d);
            for (size_t j = 0; j < ids.size(); j++)
                memcpy(part_vecs[l].data() + j * d, xb.data() + ids[j] * d, d * sizeof(float));
            std::vector<idx_t> qs;
            for (size_t q = 0; q < nq; q++) if (aq[q] == l) qs.push_back(q);
            if (qs.empty()) continue;
            std::vector<float> qv(qs.size() * d);
            for (size_t j = 0; j < qs.size(); j++) memcpy(qv.data() + j * d, xq.data() + qs[j] * d, d * sizeof(float));
            faiss::IndexFlatL2 flat(d);
            flat.add(ids.size(), part_vecs[l].data());
            std::vector<float> D(qs.size() * k);
            std::vector<idx_t> I(qs.size() * k);
            flat.search(qs.size(), qv.data(), k, D.data(), I.data());
            for (size_t j = 0; j < qs.size(); j++)
                for (int r = 0; r < k; r++) gt[qs[j] * k + r] = I[j * k + r] >= 0 ? ids[I[j * k + r]] : -1;
        }
        log("ground truth computed");
    }
    auto recall_of = [&](const std::vector<idx_t>& res) {
        double tot = 0;
        for (size_t q = 0; q < nq; q++) {
            std::unordered_set<idx_t> g(gt.begin() + q * k, gt.begin() + (q + 1) * k);
            int hit = 0;
            for (int r = 0; r < k; r++) if (res[q * k + r] >= 0 && g.count(res[q * k + r])) hit++;
            tot += (double)hit / k;
        }
        return tot / nq;
    };

    mkdir(c.out.c_str(), 0755);
    std::string tmpf = c.out + "/.tmp_index.bin";
    std::string build_csv = c.out + "/build" + c.tag + ".csv";
    std::string search_csv = c.out + "/search" + c.tag + ".csv";
    {
        std::ofstream f(build_csv);
        f << "method,build_seconds,total_bytes,build_threads,N,d\n";
        std::ofstream g(search_csv);
        g << "method,threads,efs,recall,qps_mean,qps_std,ndis_per_query,nq\n";
        std::ofstream m(c.out + "/meta" + c.tag + ".json");
        m << "{\"N\":" << N << ",\"nq\":" << nq << ",\"d\":" << d << ",\"labels\":" << L
          << ",\"avg_query_selectivity\":" << avg_sel << ",\"M\":" << c.M << ",\"efc\":" << c.efc
          << ",\"gamma\":" << c.gamma << ",\"M_beta\":" << c.M_beta << ",\"k\":" << k
          << ",\"trials\":" << c.trials << ",\"build_threads\":" << c.build_threads
          << ",\"seed\":" << c.seed << "}\n";
    }
    auto log_build = [&](const char* name, double secs, size_t bytes) {
        std::ofstream f(build_csv, std::ios::app);
        f << name << "," << secs << "," << bytes << "," << c.build_threads << "," << N << "," << d << "\n";
        log("BUILD %-18s %9.1f s  %8.3f GB", name, secs, bytes / 1e9);
    };
    log_build("Flat (raw vectors)", 0.0, N * d * sizeof(float));

    // ---------------- build ----------------
    omp_set_num_threads(c.build_threads);
    faiss::IndexHNSWFlat hnsw(d, c.M);
    hnsw.hnsw.efConstruction = c.efc;
    { double t = now_s(); hnsw.add(N, xb.data()); log_build("HNSW", now_s() - t, index_bytes(&hnsw, tmpf)); }

    faiss::IndexACORNFlat acorn_g(d, c.M, c.gamma, meta, c.M_beta);
    { double t = now_s(); acorn_g.add(N, xb.data()); log_build("ACORN-gamma", now_s() - t, index_bytes(&acorn_g, tmpf)); }

    faiss::IndexACORNFlat acorn_1(d, c.M, 1, meta, 2 * c.M);
    { double t = now_s(); acorn_1.add(N, xb.data()); log_build("ACORN-1", now_s() - t, index_bytes(&acorn_1, tmpf)); }

    std::vector<std::unique_ptr<faiss::IndexHNSWFlat>> oracle(L + 1);
    {
        double t = now_s();
        for (int l = 1; l <= L; l++) {
            oracle[l].reset(new faiss::IndexHNSWFlat(d, c.M));
            oracle[l]->hnsw.efConstruction = c.efc;
            oracle[l]->add(label_ids[l].size(), part_vecs[l].data());
        }
        double secs = now_s() - t;
        size_t bytes = 0;
        for (int l = 1; l <= L; l++) bytes += index_bytes(oracle[l].get(), tmpf);
        log_build("Oracle partition", secs, bytes);
    }
    part_vecs.clear();
    part_vecs.shrink_to_fit();

    // ---------------- search ----------------
    // A "method" is a function that runs all nq queries inside one OpenMP region
    // and returns the total number of distance computations.
    using Runner = std::function<size_t(std::vector<idx_t>&)>;

    auto acorn_runner = [&](faiss::IndexACORNFlat& idx, int efs) -> Runner {
        return [&idx, efs, &xq, &aq, &bitmap, N, d, nq, k](std::vector<idx_t>& res) {
            idx.acorn.efSearch = efs;
            faiss::SearchParametersACORN p;
            p.efSearch = efs;
            size_t ndis = 0;
#pragma omp parallel reduction(+ : ndis)
            {
                faiss::VisitedTable vt(N);
                std::unique_ptr<faiss::DistanceComputer> dc(idx.storage->get_distance_computer());
                std::vector<float> D(k);
#pragma omp for schedule(dynamic, 8)
                for (size_t q = 0; q < nq; q++) {
                    idx_t* I = res.data() + q * k;
                    dc->set_query(xq.data() + q * d);
                    faiss::maxheap_heapify(k, D.data(), I);
                    auto st = idx.acorn.hybrid_search(*dc, k, I, D.data(), vt, bitmap[aq[q]].data(), &p);
                    faiss::maxheap_reorder(k, D.data(), I);
                    ndis += st.n3;
                }
            }
            return ndis;
        };
    };

    auto postfilter_runner = [&](int efs) -> Runner {
        return [&, efs](std::vector<idx_t>& res) {
            hnsw.hnsw.efSearch = efs;
            faiss::SearchParametersHNSW p;
            p.efSearch = efs;
            size_t ndis = 0;
#pragma omp parallel reduction(+ : ndis)
            {
                faiss::VisitedTable vt(N);
                std::unique_ptr<faiss::DistanceComputer> dc(hnsw.storage->get_distance_computer());
                std::vector<float> D;
                std::vector<idx_t> I;
#pragma omp for schedule(dynamic, 8)
                for (size_t q = 0; q < nq; q++) {
                    int l = aq[q];
                    int kq = (int)std::ceil(k / sel[l]);  // gather K/s candidates (paper's baseline)
                    D.resize(kq);
                    I.resize(kq);
                    dc->set_query(xq.data() + q * d);
                    faiss::maxheap_heapify(kq, D.data(), I.data());
                    auto st = hnsw.hnsw.search(*dc, kq, I.data(), D.data(), vt, &p);
                    faiss::maxheap_reorder(kq, D.data(), I.data());
                    ndis += st.n3;
                    int got = 0;
                    for (int j = 0; j < kq && got < k; j++)
                        if (I[j] >= 0 && meta[I[j]] == l) res[q * k + got++] = I[j];
                    for (; got < k; got++) res[q * k + got] = -1;
                }
            }
            return ndis;
        };
    };

    auto oracle_runner = [&](int efs) -> Runner {
        return [&, efs](std::vector<idx_t>& res) {
            faiss::SearchParametersHNSW p;
            p.efSearch = efs;
            for (int l = 1; l <= L; l++) oracle[l]->hnsw.efSearch = efs;
            size_t ndis = 0;
#pragma omp parallel reduction(+ : ndis)
            {
                std::vector<std::unique_ptr<faiss::VisitedTable>> vts(L + 1);
                std::vector<std::unique_ptr<faiss::DistanceComputer>> dcs(L + 1);
                for (int l = 1; l <= L; l++) {
                    vts[l].reset(new faiss::VisitedTable(oracle[l]->ntotal));
                    dcs[l].reset(oracle[l]->storage->get_distance_computer());
                }
                std::vector<float> D(k);
#pragma omp for schedule(dynamic, 8)
                for (size_t q = 0; q < nq; q++) {
                    int l = aq[q];
                    idx_t* I = res.data() + q * k;
                    dcs[l]->set_query(xq.data() + q * d);
                    faiss::maxheap_heapify(k, D.data(), I);
                    auto st = oracle[l]->hnsw.search(*dcs[l], k, I, D.data(), *vts[l], &p);
                    faiss::maxheap_reorder(k, D.data(), I);
                    for (int r = 0; r < k; r++) I[r] = I[r] >= 0 ? label_ids[l][I[r]] : -1;
                    ndis += st.n3;
                }
            }
            return ndis;
        };
    };

    Runner prefilter = [&](std::vector<idx_t>& res) {
        size_t ndis = 0;
#pragma omp parallel reduction(+ : ndis)
        {
            std::vector<int64_t> ids;
            ids.reserve(N);
            std::vector<float> D(k);
#pragma omp for schedule(dynamic, 8)
            for (size_t q = 0; q < nq; q++) {
                int l = aq[q];
                ids.clear();  // step 1: evaluate the predicate over all rows
                for (size_t i = 0; i < N; i++) if (meta[i] == l) ids.push_back(i);
                // step 2: brute-force distances over the passing rows
                faiss::knn_L2sqr_by_idx(xq.data() + q * d, xb.data(), ids.data(), d, 1, ids.size(), k,
                                        D.data(), res.data() + q * k);
                ndis += ids.size();
            }
        }
        return ndis;
    };

    auto run = [&](const char* name, int threads, int efs, Runner fn) {
        std::vector<idx_t> res(nq * k, -1);
        std::vector<double> qps;
        size_t ndis = 0;
        fn(res);  // warm-up (not timed)
        for (int t = 0; t < c.trials; t++) {
            std::fill(res.begin(), res.end(), -1);
            double t0 = now_s();
            ndis = fn(res);
            qps.push_back(nq / (now_s() - t0));
        }
        double mean = std::accumulate(qps.begin(), qps.end(), 0.0) / qps.size(), var = 0;
        for (double x : qps) var += (x - mean) * (x - mean);
        double sd = qps.size() > 1 ? std::sqrt(var / (qps.size() - 1)) : 0;
        double rec = recall_of(res);
        std::ofstream f(search_csv, std::ios::app);
        f << name << "," << threads << "," << efs << "," << rec << "," << mean << "," << sd << ","
          << (double)ndis / nq << "," << nq << "\n";
        log("SEARCH %-17s T=%-2d efs=%-4d recall=%.4f  QPS=%10.1f  ndis/q=%9.1f", name, threads, efs, rec, mean,
            (double)ndis / nq);
    };

    for (int T : c.threads) {
        omp_set_num_threads(T);
        run("Pre-filter", T, 0, prefilter);
        for (int efs : c.efs) {
            run("ACORN-gamma", T, efs, acorn_runner(acorn_g, efs));
            run("ACORN-1", T, efs, acorn_runner(acorn_1, efs));
            run("HNSW post-filter", T, efs, postfilter_runner(efs));
            run("Oracle partition", T, efs, oracle_runner(efs));
        }
    }
    log("DONE");
    return 0;
}
