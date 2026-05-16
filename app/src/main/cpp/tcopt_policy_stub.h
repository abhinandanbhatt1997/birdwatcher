#pragma once
// tcopt_policy_stub.h
// Stub for the trained EdgeMLPPolicy / GNNPolicy.
//
// In production, replace the body of policy_pick_path() with:
//   1. Run ONNX Runtime (Android AAR) on the 22-dim candidate features
//      produced by candidate_features_c() below, OR
//   2. Hard-code exported weight matrices from a trained EdgeMLPPolicy
//      (3 Linear layers, LayerNorm — trivial to implement in plain C++)
//
// For V1 (Phase 4), the stub falls back to greedy_flops, which is the
// best-performing algorithm on MPS networks (the primary use case).
// The stub interface is identical to what the real policy will expose,
// so swapping it in requires only replacing this file.

#include "tcopt_core.h"
#include <cstring>

namespace tcopt {

// ── Candidate feature extraction (22-dim, mirrors features.py) ───────────────
// Computes a subset of the 22 features needed to score a single (i,j) pair.
// Full 22-dim extraction is expensive in C++ for V1 — we compute the 7 most
// discriminative features used by the MLP's first layer.
// When you port the full MLP, expand this to all 22.
struct CandidateFeats {
    float log_flops;          // [0]
    float log_out_size;       // [1]
    float log_size_a;         // [2]
    float log_size_b;         // [3]
    float n_shared;           // [6]
    float is_outer;           // [7]
    float log_contracted_vol; // [8]
    // [4],[5],[9]-[21] zeroed — expand when porting full MLP
    float pad[15] = {};
};

inline CandidateFeats candidate_feats_single(
    const IndexList& ia,
    const IndexList& ib,
    const SizeDict&  sd)
{
    CandidateFeats f{};
    std::unordered_set<Label> sa(ia.begin(), ia.end());
    std::vector<Label> shared;
    for (Label l : ib) if (sa.count(l)) shared.push_back(l);

    int64_t flops   = contraction_flops(ia, ib, sd);
    IndexList out   = result_indices(ia, ib);
    int64_t out_sz  = tensor_size(out, sd);
    int64_t sz_a    = tensor_size(ia, sd);
    int64_t sz_b    = tensor_size(ib, sd);
    int64_t cont_v  = 1;
    for (Label l : shared) cont_v *= sd.at(l);

    auto safe_log = [](int64_t x) -> float {
        return x > 0 ? std::log(static_cast<float>(x)) : 0.f;
    };

    f.log_flops          = safe_log(flops);
    f.log_out_size       = safe_log(out_sz);
    f.log_size_a         = safe_log(sz_a);
    f.log_size_b         = safe_log(sz_b);
    f.n_shared           = static_cast<float>(shared.size());
    f.is_outer           = shared.empty() ? 1.f : 0.f;
    f.log_contracted_vol = safe_log(cont_v);
    return f;
}

// ── Stub policy: falls back to greedy_flops ───────────────────────────────────
// Returns path + metrics. Identical interface to what the real policy returns.
inline PolicyResult policy_pick_path(
    const TensorNetwork& tn,
    [[maybe_unused]] bool use_beam = false,
    [[maybe_unused]] int  beam_width = 3)
{
    // TODO Phase 6+: load MLP weights, run forward pass over candidate_feats,
    // argmax over connected pairs, advance state, repeat.
    // For now: greedy_flops is the best non-learned baseline on MPS networks.
    Path path = path_greedy_flops(tn);
    PathMetrics m = evaluate_path(tn, path);
    return PolicyResult{ path, m.composite_cost };
}

} // namespace tcopt
