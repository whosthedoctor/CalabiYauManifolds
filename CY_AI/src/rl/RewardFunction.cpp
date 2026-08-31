#include "rl/RewardFunction.h"
#include <cmath>

RewardFunction::RewardFunction(const Config& cfg, torch::Device device)
    : cfg_(cfg), device_(device),
      output_dim_(cyOutputDim(cfg.h11_max)),
      sl_(cfg.h11_max),
      sym_(SymTensorIndex::build(cfg.h11_max))
{
    sym_.toTensors(ta_, tb_, tc_, tsf_, tbcf_, device);
}

void RewardFunction::toDevice(torch::Device dev) {
    device_ = dev;
    sym_.toTensors(ta_, tb_, tc_, tsf_, tbcf_, dev);
}

// ─── Decoders ────────────────────────────────────────────────────────────────
torch::Tensor RewardFunction::decodeH11(const torch::Tensor& raw) const {
    return (raw.slice(1, sl_.h11_start, sl_.h11_start+1) + 1.f) * 0.5f
           * (float)(cfg_.h11_max - 1) + 1.f;
}
torch::Tensor RewardFunction::decodeH21(const torch::Tensor& raw) const {
    return (raw.slice(1, sl_.h21_start, sl_.h21_start+1) + 1.f) * 0.5f
           * (float)cfg_.h21_max;
}
torch::Tensor RewardFunction::decodeI(const torch::Tensor& raw) const {
    return raw.slice(1, sl_.I_start, sl_.I_end) * cfg_.i_scale;
}
torch::Tensor RewardFunction::decodeC2(const torch::Tensor& raw) const {
    return raw.slice(1, sl_.c2_start, sl_.c2_end) * cfg_.c2_scale;
}
torch::Tensor RewardFunction::decodeBundle(const torch::Tensor& raw) const {
    int batch = (int)raw.size(0);
    return raw.slice(1, sl_.bun_start, sl_.bun_end).view({batch, 5, cfg_.h11_max})
             * cfg_.bundle_scale;
}
torch::Tensor RewardFunction::decodeKahler(const torch::Tensor& raw) const {
    return (raw.slice(1, sl_.kah_start, sl_.kah_end) + 1.f) * 0.5f * cfg_.kahler_max;
}
torch::Tensor RewardFunction::decodeTopology(const torch::Tensor& raw) const {
    return torch::cat({decodeH11(raw), decodeH21(raw)}, 1);   // [batch,2]
}
torch::Tensor RewardFunction::decodeTopologyNormalized(const torch::Tensor& raw) const {
    float h11_max = std::max(1, cfg_.h11_max);
    float h21_max = std::max(1, cfg_.h21_max);
    auto h11n = decodeH11(raw) / h11_max;   // ~[0,1]
    auto h21n = decodeH21(raw) / h21_max;   // ~[0,1]
    return torch::cat({h11n, h21n}, 1);     // [batch,2], both dims comparable scale
}

// ─── Reward components ────────────────────────────────────────────────────────
torch::Tensor RewardFunction::chiralReward(const torch::Tensor& h11,
                                            const torch::Tensor& h21) const {
    auto chiral  = (h11 - h21).abs();
    auto gaussian= torch::exp(-0.5f * (chiral - 3.f).pow(2));
    auto spike   = torch::sigmoid(10.f * (1.f - (chiral - 3.f).abs()));
    return cfg_.reward_w_chiral * (gaussian + spike);
}

torch::Tensor RewardFunction::su5Reward(const torch::Tensor& bundle) const {
    auto bundle_sum = bundle.sum(1);
    auto violation  = bundle_sum.pow(2).sum(1, true);
    return -cfg_.reward_w_su5 * violation;
}

torch::Tensor RewardFunction::anomalyReward(const torch::Tensor& I_flat,
                                             const torch::Tensor& bundle,
                                             const torch::Tensor& c2) const {
    int batch = (int)I_flat.size(0);
    int h     = cfg_.h11_max;
    int n_I   = sym_.n_unique;
    auto B_bk = bundle.index_select(2, tb_);
    auto B_ck = bundle.index_select(2, tc_);
    auto BB   = (B_bk * B_ck).sum(1);
    auto contrib = 0.5f * tbcf_.unsqueeze(0) * I_flat * BB;
    auto c2V = torch::zeros({batch, h}, I_flat.options());
    c2V.scatter_add_(1, ta_.unsqueeze(0).expand({batch, n_I}), contrib);
    auto resid = (c2V - c2).pow(2).mean(1, true);
    return -cfg_.reward_w_anomaly * resid;
}

torch::Tensor RewardFunction::kahlerReward(const torch::Tensor& I_flat,
                                            const torch::Tensor& t) const {
    auto ta_vals  = t.index_select(1, ta_);
    auto tb_vals  = t.index_select(1, tb_);
    auto tc_vals  = t.index_select(1, tc_);
    auto vol_terms= tsf_.unsqueeze(0) * I_flat * ta_vals * tb_vals * tc_vals;
    auto volume   = vol_terms.sum(1, true);
    auto pos_reward = torch::tanh(volume / (cfg_.kahler_max * cfg_.kahler_max * 0.1f)) * 2.f;
    auto neg_penalty= torch::relu(-volume) * 0.1f;
    return cfg_.reward_w_kahler * (pos_reward - neg_penalty);
}

torch::Tensor RewardFunction::yukawaReward(const torch::Tensor& I_flat,
                                            const torch::Tensor& bundle) const {
    auto B0_a = bundle.select(1, 0).index_select(1, ta_);
    auto B1_b = bundle.select(1, 1).index_select(1, tb_);
    auto B2_c = bundle.select(1, 2).index_select(1, tc_);
    auto yukawa_terms = tsf_.unsqueeze(0) * I_flat * B0_a * B1_b * B2_c;
    auto yukawa = yukawa_terms.sum(1, true).abs();
    return cfg_.reward_w_yukawa * torch::tanh(yukawa /
           (cfg_.i_scale * cfg_.bundle_scale * cfg_.bundle_scale * cfg_.bundle_scale));
}

torch::Tensor RewardFunction::eulerReward(const torch::Tensor& h11,
                                           const torch::Tensor& h21) const {
    auto euler    = 2.f * (h11 - h21);
    auto overflow = torch::relu(euler.abs() - 500.f);
    return -cfg_.reward_w_euler * overflow.pow(2) * 1e-3f;
}

torch::Tensor RewardFunction::bundleSpreadReward(const torch::Tensor& bundle) const {
    auto mean_sq = bundle.pow(2).mean(std::vector<int64_t>{1, 2});
    auto reward  = cfg_.reward_w_bundle_spread *
                   torch::tanh(mean_sq / std::max(cfg_.bundle_spread_target, 1e-6f));
    return reward.unsqueeze(-1);
}

torch::Tensor RewardFunction::hodgeCentralityPrior(const torch::Tensor& h11) const {
    // Per-sample prior only — deliberately has no access to other samples in
    // the batch, so it cannot reward/penalize population diversity. It just
    // keeps h11 away from the [1, h11_max] boundaries. See TrainingLoop::step
    // for the actual anti-monoculture mechanism (loss_topo_div/loss_topo_nov).
    float center = cfg_.h11_max * 0.5f;
    float sigma  = cfg_.h11_max * 0.3f;
    auto  z      = (h11 - center) / sigma;
    return cfg_.reward_w_hodge_prior * torch::exp(-0.5f * z.pow(2));
}

// ─── Main batch reward ────────────────────────────────────────────────────────
torch::Tensor RewardFunction::computeBatch(const torch::Tensor& manifolds) const {
    auto h11    = decodeH11(manifolds);
    auto h21    = decodeH21(manifolds);
    auto I_flat = decodeI(manifolds);
    auto c2     = decodeC2(manifolds);
    auto bundle = decodeBundle(manifolds);
    auto t      = decodeKahler(manifolds);

    auto r_chiral  = chiralReward(h11, h21);
    auto r_su5     = su5Reward(bundle);
    auto r_anomaly = anomalyReward(I_flat, bundle, c2);
    auto r_kahler  = kahlerReward(I_flat, t);
    auto r_yukawa  = yukawaReward(I_flat, bundle);
    auto r_euler   = eulerReward(h11, h21);
    auto r_bundle  = bundleSpreadReward(bundle);
    auto r_hodge   = hodgeCentralityPrior(h11);

    auto total = (r_chiral + r_su5 + r_anomaly + r_kahler + r_yukawa
                + r_euler + r_bundle + r_hodge).squeeze(-1);
    return total;
}

// ─── Single-manifold decode for display/logging ───────────────────────────────
// Populates both reward breakdown AND raw geometric data (bundle matrix,
// Kähler moduli, c₂ class, diagonal intersection numbers).
CYManifold RewardFunction::decode(const torch::Tensor& row_1d, int64_t iter) const {
    auto row = row_1d.unsqueeze(0).to(torch::kCPU).to(torch::kFloat);

    auto h11_f  = decodeH11(row).item<float>();
    auto h21_f  = decodeH21(row).item<float>();
    auto I_flat = decodeI(row);
    auto c2     = decodeC2(row);
    auto bundle = decodeBundle(row);
    auto t      = decodeKahler(row);

    CYManifold m;
    m.h11          = static_cast<int>(std::round(h11_f));
    m.h21          = static_cast<int>(std::round(h21_f));
    m.euler        = 2 * (m.h11 - m.h21);
    m.chiral_index = std::abs(m.h11 - m.h21);
    m.iteration    = iter;

    // ── Raw geometric data ────────────────────────────────────────────────────
    int h = cfg_.h11_max;
    m.h11_max_stored = h;

    // Bundle matrix B[i][a] — row-major: index = i*h + a
    {
        auto bun = bundle.squeeze(0).contiguous().cpu();  // [5, h11_max]
        m.bundle_matrix.reserve(5 * h);
        for (int i = 0; i < 5; i++)
            for (int a = 0; a < h; a++)
                m.bundle_matrix.push_back(bun[i][a].item<float>());
    }
    // Kähler moduli t^a
    {
        auto kah = t.squeeze(0).cpu();
        m.kahler_moduli.reserve(h);
        for (int a = 0; a < h; a++)
            m.kahler_moduli.push_back(kah[a].item<float>());
    }
    // Second Chern class c₂(TX)_a
    {
        auto c2v = c2.squeeze(0).cpu();
        m.c2_class.reserve(h);
        for (int a = 0; a < h; a++)
            m.c2_class.push_back(c2v[a].item<float>());
    }
    // Diagonal intersection numbers I_{aaa}
    {
        auto Iv = I_flat.squeeze(0).cpu();
        m.intersection_diag.resize(h, 0.0f);
        for (int k = 0; k < sym_.n_unique; k++)
            if (sym_.a[k] == sym_.b[k] && sym_.b[k] == sym_.c[k])
                m.intersection_diag[sym_.a[k]] = Iv[k].item<float>();
    }

    // ── SU(5) violation ───────────────────────────────────────────────────────
    {
        auto bsum = bundle.sum(1);
        m.su5_violation = bsum.norm().item<float>();
    }

    // ── Reward breakdown ──────────────────────────────────────────────────────
    RewardFunction cpu_rf(cfg_, torch::kCPU);
    auto vol_t = cpu_rf.kahlerReward(I_flat, t);
    auto yuk_t = cpu_rf.yukawaReward(I_flat, bundle);
    auto an_t  = cpu_rf.anomalyReward(I_flat, bundle, c2);

    m.kahler_volume = vol_t.item<float>();
    m.yukawa_top    = yuk_t.item<float>();
    m.anomaly_resid = -an_t.item<float>() / std::max(cfg_.reward_w_anomaly, 1e-6f);

    m.r_chiral  = cpu_rf.chiralReward(
                      torch::tensor({{h11_f}}), torch::tensor({{h21_f}})).item<float>();
    m.r_su5     = cpu_rf.su5Reward(bundle).item<float>();
    m.r_anomaly = an_t.item<float>();
    m.r_kahler  = vol_t.item<float>();
    m.r_yukawa  = yuk_t.item<float>();
    m.r_euler   = cpu_rf.eulerReward(
                      torch::tensor({{h11_f}}), torch::tensor({{h21_f}})).item<float>();
    m.r_bundle_spread   = cpu_rf.bundleSpreadReward(bundle).item<float>();
    // Field name r_hodge_diversity kept for JSON/frontend compatibility, but
    // this is the centrality prior, not a measure of population diversity.
    m.r_hodge_diversity = cpu_rf.hodgeCentralityPrior(torch::tensor({{h11_f}})).item<float>();

    m.reward = m.r_chiral + m.r_su5 + m.r_anomaly + m.r_kahler
             + m.r_yukawa + m.r_euler + m.r_bundle_spread + m.r_hodge_diversity;

    return m;
}
