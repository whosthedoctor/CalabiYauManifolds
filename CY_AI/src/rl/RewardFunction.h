#pragma once
#include <torch/torch.h>
#include "config/Config.h"
#include "utils/MathUtils.h"
#include "manifold/CYManifold.h"

// ─────────────────────────────────────────────────────────────────────────────
// RewardFunction
//
// Computes a fully-differentiable approximation of Standard-Model spectrum
// quality for a batch of CY manifold tensors output by the Generator.
//
// Physics approximations implemented
// ───────────────────────────────────
// 1. Chiral generations  |h¹¹ − h²¹| ≈ 3  (Gaussian reward centred at 3)
// 2. SU(5) bundle condition  Σ_i k_i^a = 0  for each Kähler index a
// 3. Anomaly cancellation  c₂(V)_a ≈ c₂(TX)_a  via scatter-add
// 4. Kähler volume positivity  (1/6) I_{abc} t^a t^b t^c > 0
// 5. Top-quark Yukawa coupling  |I_{abc} B₀ᵃ B₁ᵇ B₂ᶜ| > 0
// 6. Euler-characteristic bound  |χ| ≤ 500  (known manifolds stay in range)
// 7. Bundle non-degeneracy  mean(B²) target  (escapes the B=0 trap — SU(5)
//    and anomaly penalties are flat at B=0, and Yukawa's cubic gradient
//    vanishes there too, so nothing else pulls the bundle away from zero)
// 8. Hodge centrality prior  — small per-sample nudge keeping h11 away from
//    the edges of [1, h11_max]. NOT population diversity; see
//    hodgeCentralityPrior() and TrainingLoop::step()'s topology-scoped terms.
// ─────────────────────────────────────────────────────────────────────────────
class RewardFunction {
public:
    RewardFunction(const Config& cfg, torch::Device device);

    // Main entry: returns [batch] reward tensor (differentiable w.r.t. manifolds).
    torch::Tensor computeBatch(const torch::Tensor& manifolds) const;

    // Decode a single row from the flat generator output into a CYManifold struct.
    // The reward breakdown fields are populated here.
    CYManifold decode(const torch::Tensor& row_1d, int64_t iter = 0) const;

    // Move index tensors to a new device (called if device changes at runtime)
    void toDevice(torch::Device dev);

    // Decode (h11,h21) at their raw scales — h11 in ~[1,h11_max], h21 in
    // ~[0,h21_max]. Do NOT combine these into a single variance/distance
    // metric without normalizing first: h21_max can be >20x h11_max (e.g.
    // 200 vs 8), so an unnormalized combination is dominated almost
    // entirely by h21, leaving h11 — the dimension actually observed
    // collapsing — with negligible influence on the resulting gradient.
    torch::Tensor decodeTopology(const torch::Tensor& raw) const;

    // Same as above but each dimension divided by its own *_max, so both
    // live on a comparable ~[0,1] scale. Use THIS (not decodeTopology) for
    // anything that combines h11 and h21 into one variance/distance number,
    // e.g. TrainingLoop::step()'s loss_topo_div/loss_topo_nov.
    torch::Tensor decodeTopologyNormalized(const torch::Tensor& raw) const;

private:
    Config      cfg_;
    torch::Device device_;
    int         output_dim_;
    CYSlices    sl_;
    SymTensorIndex sym_;

    // Pre-registered index tensors on device_ (Long)
    torch::Tensor ta_, tb_, tc_;
    // Symmetry-factor tensor on device_ (Float)
    torch::Tensor tsf_, tbcf_;

    // ── Private helpers (operate on full batch tensors) ──────────────────────
    torch::Tensor decodeH11(const torch::Tensor& raw) const;  // [batch,1]
    torch::Tensor decodeH21(const torch::Tensor& raw) const;  // [batch,1]
    torch::Tensor decodeI  (const torch::Tensor& raw) const;  // [batch, n_I]
    torch::Tensor decodeC2 (const torch::Tensor& raw) const;  // [batch, h11_max]
    torch::Tensor decodeBundle(const torch::Tensor& raw) const; // [batch,5,h11_max]
    torch::Tensor decodeKahler(const torch::Tensor& raw) const; // [batch, h11_max]

    torch::Tensor chiralReward      (const torch::Tensor& h11, const torch::Tensor& h21) const;
    torch::Tensor su5Reward         (const torch::Tensor& bundle) const;
    torch::Tensor anomalyReward     (const torch::Tensor& I, const torch::Tensor& bundle, const torch::Tensor& c2) const;
    torch::Tensor kahlerReward      (const torch::Tensor& I, const torch::Tensor& t) const;
    torch::Tensor yukawaReward      (const torch::Tensor& I, const torch::Tensor& bundle) const;
    torch::Tensor eulerReward       (const torch::Tensor& h11, const torch::Tensor& h21) const;
    torch::Tensor bundleSpreadReward(const torch::Tensor& bundle) const;

    // NOT a diversity mechanism — a per-sample Gaussian prior that nudges h11
    // toward h11_max/2. It has no notion of other samples, so it cannot by
    // itself prevent (or even measure) collapse onto a single topology. Real
    // topology-diversity pressure is TrainingLoop's loss_topo_div/loss_topo_nov,
    // which use decodeTopology() above. Kept as a mild prior so the model
    // doesn't drift toward the edges of the allowed h11 range.
    torch::Tensor hodgeCentralityPrior(const torch::Tensor& h11) const;
};
