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
    float lambda_diversity   = 0.03f;
    float lambda_novelty     = 0.05f;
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
