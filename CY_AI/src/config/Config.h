#pragma once
#include <string>
#include <nlohmann/json.hpp>

struct Config {
    // ── Manifold geometry ───────────────────────────────────────────────────
    int   latent_dim    = 128;
    int   h11_max       = 8;
    int   h21_max       = 200;
    float i_scale       = 10.0f;
    float c2_scale      = 20.0f;
    float bundle_scale  = 5.0f;
    float kahler_max    = 100.0f;

    // ── Training ─────────────────────────────────────────────────────────────
    int   batch_size         = 128;
    float lr_gen             = 5e-5f;
    float lr_disc            = 2e-5f;
    float lr_critic          = 5e-4f;
    float lambda_gp          = 10.0f;
    float lambda_gan         = 0.005f;
    float lambda_rl          = 1.0f;
    float lambda_diversity   = 0.03f;   // batch-variance pressure over the FULL raw output
    float lambda_novelty     = 0.05f;   // novelty-vs-replay pressure over the FULL raw output
    // NOTE: the two above act on the entire ~178-dim raw output vector, of which
    // (h11,h21) are only 2 dims — they can be "satisfied" almost entirely through
    // the much higher-dimensional bundle/moduli/intersection space, leaving the
    // generator free to collapse onto a single topology. The two below are scoped
    // to (h11,h21) ONLY, so topology collapse actually costs something.
    // Scaled up from the original 0.06/0.10: those were tuned against
    // decodeTopology() (raw h11/h21 scale), but step() now uses
    // decodeTopologyNormalized() (~[0,1] each), whose variance/distance
    // values run roughly 10-50x smaller. Treat these as a starting point —
    // watch the Hodge scatter after a rebuild and retune via the Config tab
    // (safe to change live now, see refreshLightweight()).
    float lambda_topo_diversity = 1.5f;    // batch-variance pressure on (h11,h21) only
    float lambda_topo_novelty   = 2.5f;    // novelty-vs-replay pressure on (h11,h21) only
    int   disc_steps_per_gen = 3;
    int   bootstrap_iters    = 2000;

    // ── Replay buffer ────────────────────────────────────────────────────────
    int   min_buffer_size  = 256;
    int   max_buffer_size  = 50000;
    float replay_threshold = 5.0f;

    // ── Exploration / anti-stagnation ────────────────────────────────────────
    int   stagnation_threshold = 5000;
    float perturbation_scale   = 0.0003f;

    // ── Reward weights ───────────────────────────────────────────────────────
    float reward_w_chiral        = 10.0f;
    float reward_w_su5           = 3.0f;
    float reward_w_anomaly       = 3.0f;
    float reward_w_kahler        = 2.0f;
    float reward_w_yukawa        = 4.5f;
    float reward_w_euler         = 0.5f;
    float reward_w_bundle_spread = 1.5f;
    float bundle_spread_target   = 4.0f;
    // NOTE: this is a per-sample prior nudging h11 toward h11_max/2 — it is NOT
    // a population-diversity mechanism (it has no notion of "other samples").
    // Keep it small; real anti-monoculture pressure comes from lambda_topo_*
    // above. See RewardFunction::hodgeCentralityPrior.
    float reward_w_hodge_prior   = 0.5f;

    // ── Checkpointing ────────────────────────────────────────────────────────
    std::string checkpoint_dir  = "checkpoints";
    int         save_every_n    = 10000;   // save every N training iterations

    // ── Logging / server ─────────────────────────────────────────────────────
    int log_every_n         = 50;
    int metrics_history_len = 500;
    int http_port           = 8765;

    // ── I/O ──────────────────────────────────────────────────────────────────
    static Config load(const std::string& path);
    void          save(const std::string& path) const;
    nlohmann::json toJson() const;
    void           fromJson(const nlohmann::json& j);
};
