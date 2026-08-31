#include "Config.h"
#include <fstream>
#include <stdexcept>

#define GET(j, key, def) (j.contains(#key) ? j[#key].get<decltype(def)>() : def)

void Config::fromJson(const nlohmann::json& j) {
    latent_dim        = GET(j, latent_dim,        128);
    h11_max           = GET(j, h11_max,            8);
    h21_max           = GET(j, h21_max,          200);
    i_scale           = GET(j, i_scale,          10.0f);
    c2_scale          = GET(j, c2_scale,         20.0f);
    bundle_scale      = GET(j, bundle_scale,      5.0f);
    kahler_max        = GET(j, kahler_max,       100.0f);

    batch_size         = GET(j, batch_size,        128);
    lr_gen             = GET(j, lr_gen,           5e-5f);
    lr_disc            = GET(j, lr_disc,          2e-5f);
    lr_critic          = GET(j, lr_critic,        5e-4f);
    lambda_gp          = GET(j, lambda_gp,        10.0f);
    lambda_gan         = GET(j, lambda_gan,       0.005f);
    lambda_rl          = GET(j, lambda_rl,         1.0f);
    lambda_diversity   = GET(j, lambda_diversity,  0.03f);
    lambda_novelty     = GET(j, lambda_novelty,    0.05f);
    lambda_topo_diversity = GET(j, lambda_topo_diversity, 1.5f);
    lambda_topo_novelty   = GET(j, lambda_topo_novelty,   2.5f);
    disc_steps_per_gen = GET(j, disc_steps_per_gen, 3);
    bootstrap_iters    = GET(j, bootstrap_iters,  2000);

    min_buffer_size   = GET(j, min_buffer_size,    256);
    max_buffer_size   = GET(j, max_buffer_size,  50000);
    replay_threshold  = GET(j, replay_threshold,   5.0f);

    stagnation_threshold = GET(j, stagnation_threshold, 5000);
    perturbation_scale   = GET(j, perturbation_scale,   0.0003f);

    reward_w_chiral        = GET(j, reward_w_chiral,        10.0f);
    reward_w_su5           = GET(j, reward_w_su5,            3.0f);
    reward_w_anomaly       = GET(j, reward_w_anomaly,        3.0f);
    reward_w_kahler        = GET(j, reward_w_kahler,         2.0f);
    reward_w_yukawa        = GET(j, reward_w_yukawa,         4.5f);
    reward_w_euler         = GET(j, reward_w_euler,          0.5f);
    reward_w_bundle_spread = GET(j, reward_w_bundle_spread,  1.5f);
    bundle_spread_target   = GET(j, bundle_spread_target,    4.0f);
    reward_w_hodge_prior   = GET(j, reward_w_hodge_prior,    0.5f);

    checkpoint_dir  = GET(j, checkpoint_dir,  std::string("checkpoints"));
    save_every_n    = GET(j, save_every_n,    10000);

    log_every_n         = GET(j, log_every_n,         50);
    metrics_history_len = GET(j, metrics_history_len, 500);
    http_port           = GET(j, http_port,         8765);
}

nlohmann::json Config::toJson() const {
    return {
        {"latent_dim",         latent_dim},
        {"h11_max",            h11_max},
        {"h21_max",            h21_max},
        {"i_scale",            i_scale},
        {"c2_scale",           c2_scale},
        {"bundle_scale",       bundle_scale},
        {"kahler_max",         kahler_max},
        {"batch_size",         batch_size},
        {"lr_gen",             lr_gen},
        {"lr_disc",            lr_disc},
        {"lr_critic",          lr_critic},
        {"lambda_gp",          lambda_gp},
        {"lambda_gan",         lambda_gan},
        {"lambda_rl",          lambda_rl},
        {"lambda_diversity",   lambda_diversity},
        {"lambda_novelty",     lambda_novelty},
        {"lambda_topo_diversity", lambda_topo_diversity},
        {"lambda_topo_novelty",   lambda_topo_novelty},
        {"disc_steps_per_gen", disc_steps_per_gen},
        {"bootstrap_iters",    bootstrap_iters},
        {"min_buffer_size",    min_buffer_size},
        {"max_buffer_size",    max_buffer_size},
        {"replay_threshold",   replay_threshold},
        {"stagnation_threshold", stagnation_threshold},
        {"perturbation_scale", perturbation_scale},
        {"reward_w_chiral",          reward_w_chiral},
        {"reward_w_su5",             reward_w_su5},
        {"reward_w_anomaly",         reward_w_anomaly},
        {"reward_w_kahler",          reward_w_kahler},
        {"reward_w_yukawa",          reward_w_yukawa},
        {"reward_w_euler",           reward_w_euler},
        {"reward_w_bundle_spread",   reward_w_bundle_spread},
        {"bundle_spread_target",     bundle_spread_target},
        {"reward_w_hodge_prior",     reward_w_hodge_prior},
        {"checkpoint_dir",     checkpoint_dir},
        {"save_every_n",       save_every_n},
        {"log_every_n",        log_every_n},
        {"metrics_history_len",metrics_history_len},
        {"http_port",          http_port}
    };
}

Config Config::load(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Cannot open config: " + path);
    nlohmann::json j;
    f >> j;
    Config cfg;
    cfg.fromJson(j);
    return cfg;
}

void Config::save(const std::string& path) const {
    std::ofstream f(path);
    if (!f.is_open()) throw std::runtime_error("Cannot write config: " + path);
    f << toJson().dump(2);
}
