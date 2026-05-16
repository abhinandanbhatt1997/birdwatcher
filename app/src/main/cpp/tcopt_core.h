#pragma once
// tcopt_core.h
// Direct C++ port of tcopt/simulator/network.py + tcopt/simulator/cost.py
// No dynamic allocation in hot path — all vectors pre-reserved.
// Matches Python semantics exactly so benchmark numbers transfer directly.

#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tcopt {

// ── Index label: int rather than string for speed ────────────────────────────
// Caller maps string labels → int IDs before calling into C++.
using Label     = int32_t;
using IndexList = std::vector<Label>;
using SizeDict  = std::unordered_map<Label, int64_t>;
using Path      = std::vector<std::pair<int,int>>;

// ── TensorNetwork ─────────────────────────────────────────────────────────────
struct TensorNetwork {
    std::vector<IndexList> inputs;   // inputs[i] = index labels of tensor i
    IndexList              output;   // free (uncontracted) output labels
    SizeDict               size_dict;

    int n_tensors() const { return static_cast<int>(inputs.size()); }

    int64_t tensor_size(const IndexList& inds) const {
        if (inds.empty()) return 1;
        int64_t s = 1;
        for (Label l : inds) s *= size_dict.at(l);
        return s;
    }

    std::vector<int64_t> shapes() const {
        std::vector<int64_t> out;
        out.reserve(inputs.size());
        for (auto& inds : inputs) out.push_back(tensor_size(inds));
        return out;
    }
};

// ── Primitive cost operations ─────────────────────────────────────────────────

// FLOPs to contract tensor A (inds_a) with tensor B (inds_b).
// = 2 * product of ALL involved dimensions (contracted + free).
inline int64_t contraction_flops(
    const IndexList& inds_a,
    const IndexList& inds_b,
    const SizeDict&  size_dict)
{
    std::unordered_set<Label> all(inds_a.begin(), inds_a.end());
    all.insert(inds_b.begin(), inds_b.end());
    int64_t prod = 2;
    for (Label l : all) prod *= size_dict.at(l);
    return prod;
}

// Indices of the result of contracting A and B.
// Free indices from A first, then free from B (contracted indices removed).
inline IndexList result_indices(
    const IndexList& inds_a,
    const IndexList& inds_b)
{
    std::unordered_set<Label> shared(inds_a.begin(), inds_a.end());
    // keep only labels that are in BOTH
    std::unordered_set<Label> shared_set;
    for (Label l : inds_b)
        if (shared.count(l)) shared_set.insert(l);

    IndexList out;
    for (Label l : inds_a)
        if (!shared_set.count(l)) out.push_back(l);
    for (Label l : inds_b)
        if (!shared_set.count(l)) out.push_back(l);
    return out;
}

inline int64_t tensor_size(const IndexList& inds, const SizeDict& sd) {
    if (inds.empty()) return 1;
    int64_t s = 1;
    for (Label l : inds) s *= sd.at(l);
    return s;
}

// ── PathMetrics ───────────────────────────────────────────────────────────────
struct PathMetrics {
    int64_t              total_flops        = 0;
    int64_t              peak_memory        = 0;   // scalar elements
    int64_t              peak_memory_bytes  = 0;   // float32
    std::vector<int64_t> flops_per_step;
    std::vector<int64_t> memory_per_step;
    double               composite_cost     = 0.0;
};

// Simulate executing a contraction path symbolically.
// Mirrors evaluate_path() + composite_cost() from Python exactly.
inline PathMetrics evaluate_path(
    const TensorNetwork& tn,
    const Path& path,
    double alpha = 1.0,
    double beta  = 3.0,
    double gamma = 0.5)
{
    // Mutable state: working copy of index lists + sizes
    std::vector<IndexList> cur(tn.inputs);
    std::vector<int64_t>   sizes;
    sizes.reserve(cur.size());
    for (auto& inds : cur) sizes.push_back(tensor_size(inds, tn.size_dict));

    PathMetrics m;
    m.flops_per_step.reserve(path.size());
    m.memory_per_step.reserve(path.size());

    int64_t total_mem = 0;
    for (auto s : sizes) total_mem += s;
    m.peak_memory = total_mem;

    for (auto [i, j] : path) {
        const IndexList& ia = cur[i];
        const IndexList& ib = cur[j];

        int64_t step_flops = contraction_flops(ia, ib, tn.size_dict);
        m.total_flops += step_flops;

        IndexList out_inds = result_indices(ia, ib);
        int64_t   out_size = tensor_size(out_inds, tn.size_dict);

        // peak during this step = current total + new result (before freeing i,j)
        int64_t peak_now = total_mem + out_size;
        m.peak_memory = std::max(m.peak_memory, peak_now);

        // update working state — remove higher index first
        int hi = std::max(i, j), lo = std::min(i, j);
        total_mem -= sizes[hi]; cur.erase(cur.begin() + hi);   sizes.erase(sizes.begin() + hi);
        total_mem -= sizes[lo]; cur.erase(cur.begin() + lo);   sizes.erase(sizes.begin() + lo);
        cur.push_back(out_inds);
        sizes.push_back(out_size);
        total_mem += out_size;

        m.flops_per_step.push_back(step_flops);
        m.memory_per_step.push_back(out_size);
    }

    m.peak_memory_bytes = m.peak_memory * 4; // float32
    // C(S) = alpha*FLOPs + beta*Memory + gamma*Communication
    // Single-device: communication ≈ memory pressure
    double comm = static_cast<double>(m.peak_memory_bytes);
    m.composite_cost =
        alpha * static_cast<double>(m.total_flops) +
        beta  * static_cast<double>(m.peak_memory_bytes) +
        gamma * comm;

    return m;
}

// ── Baseline path finders ─────────────────────────────────────────────────────

// Memory-greedy: minimise output tensor size, prefer connected pairs.
// Direct port of path_greedy_ours() from wrappers.py.
inline Path path_greedy_size(const TensorNetwork& tn) {
    std::vector<IndexList> cur(tn.inputs);
    Path path;
    path.reserve(tn.n_tensors() - 1);

    while (static_cast<int>(cur.size()) > 1) {
        int   best_i = 0, best_j = 1;
        bool  best_is_outer = true;
        int64_t best_cost   = std::numeric_limits<int64_t>::max();

        int n = static_cast<int>(cur.size());
        for (int a = 0; a < n; ++a) {
            for (int b = a + 1; b < n; ++b) {
                std::unordered_set<Label> sa(cur[a].begin(), cur[a].end());
                bool is_outer = true;
                for (Label l : cur[b]) if (sa.count(l)) { is_outer = false; break; }

                IndexList out = result_indices(cur[a], cur[b]);
                int64_t   sz  = tensor_size(out, tn.size_dict);

                // Lexicographic: (is_outer, size) < (best_is_outer, best_cost)
                if (is_outer < best_is_outer ||
                    (is_outer == best_is_outer && sz < best_cost)) {
                    best_is_outer = is_outer;
                    best_cost = sz;
                    best_i = a; best_j = b;
                }
            }
        }

        path.push_back({best_i, best_j});
        IndexList out = result_indices(cur[best_i], cur[best_j]);
        int hi = std::max(best_i, best_j), lo = std::min(best_i, best_j);
        cur.erase(cur.begin() + hi);
        cur.erase(cur.begin() + lo);
        cur.push_back(out);
    }
    return path;
}

// FLOPs-greedy: minimise per-step FLOPs, tiebreak by output size.
// Direct port of path_greedy_flops() from wrappers.py.
inline Path path_greedy_flops(const TensorNetwork& tn) {
    std::vector<IndexList> cur(tn.inputs);
    Path path;
    path.reserve(tn.n_tensors() - 1);

    while (static_cast<int>(cur.size()) > 1) {
        int     best_i = 0, best_j = 1;
        int64_t best_flops = std::numeric_limits<int64_t>::max();
        int64_t best_out   = std::numeric_limits<int64_t>::max();

        int n = static_cast<int>(cur.size());
        for (int a = 0; a < n; ++a) {
            for (int b = a + 1; b < n; ++b) {
                int64_t f = contraction_flops(cur[a], cur[b], tn.size_dict);
                IndexList out = result_indices(cur[a], cur[b]);
                int64_t   sz  = tensor_size(out, tn.size_dict);

                if (f < best_flops || (f == best_flops && sz < best_out)) {
                    best_flops = f; best_out = sz;
                    best_i = a; best_j = b;
                }
            }
        }

        path.push_back({best_i, best_j});
        IndexList out = result_indices(cur[best_i], cur[best_j]);
        int hi = std::max(best_i, best_j), lo = std::min(best_i, best_j);
        cur.erase(cur.begin() + hi);
        cur.erase(cur.begin() + lo);
        cur.push_back(out);
    }
    return path;
}

// Random ordering — floor baseline, reproducible with seed.
inline Path path_random(const TensorNetwork& tn, uint32_t seed = 42) {
    std::vector<IndexList> cur(tn.inputs);
    Path path;
    path.reserve(tn.n_tensors() - 1);

    // LCG for portability (no std::mt19937 overhead in hot path)
    uint64_t rng = seed;
    auto next_int = [&](int n) -> int {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((rng >> 33) % static_cast<uint64_t>(n));
    };

    while (static_cast<int>(cur.size()) > 1) {
        int n = static_cast<int>(cur.size());
        int a = next_int(n);
        int b = next_int(n - 1);
        if (b >= a) b++;
        int lo = std::min(a, b), hi = std::max(a, b);
        path.push_back({lo, hi});
        IndexList out = result_indices(cur[lo], cur[hi]);
        cur.erase(cur.begin() + hi);
        cur.erase(cur.begin() + lo);
        cur.push_back(out);
    }
    return path;
}

// ── Policy stub — forward declaration ────────────────────────────────────────
// Implemented in tcopt_policy_stub.h.
// Production: replace with trained GNN/MLP weights converted to ONNX or
// raw float arrays inferred in C++ (no PyTorch dependency on device).
struct PolicyResult {
    Path   path;
    double composite_cost = 0.0;
};

} // namespace tcopt
