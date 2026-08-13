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
    torch::Tensor hodgeDiversity    (const torch::Tensor& h11) const;
};
