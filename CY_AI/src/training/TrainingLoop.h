#pragma once
#include <torch/torch.h>
#include <atomic>
#include <mutex>
#include <deque>
#include <vector>
#include <string>
#include <memory>
#include "config/Config.h"
#include "manifold/CYManifold.h"
#include "rl/ReplayBuffer.h"

// ─────────────────────────────────────────────────────────────────────────────
// TrainingState  — shared between training thread and HTTP server thread
// ─────────────────────────────────────────────────────────────────────────────
struct TrainingState {
    std::atomic<bool>  is_running{false};
    std::atomic<bool>  should_stop{false};
    std::atomic<bool>  should_pause{false};
    std::atomic<bool>  save_requested{false};   // set by HTTP /checkpoint/save
    std::atomic<int>   iteration{0};
    std::atomic<int>   phase{1};
    std::atomic<float> best_reward{-1e9f};
    std::atomic<int>   n_sm_candidates{0};
    std::atomic<int>   buffer_size{0};

    // Checkpoint status (read by HTTP thread for /checkpoint/status)
    mutable std::mutex  ckpt_mutex;
    int64_t             last_save_ms   = 0;
    int                 last_save_iter = -1;
    bool                checkpoint_exists = false;
    std::string         checkpoint_dir;

    mutable std::mutex                metrics_mutex;
    std::deque<float>                 gen_loss_hist;
    std::deque<float>                 disc_loss_hist;
    std::deque<float>                 reward_hist;
    std::deque<int>                   iter_hist;
    std::deque<CYManifold>            best_manifolds;
    std::string                       device_name;

    mutable std::mutex config_mutex;
    std::atomic<bool>  config_dirty{false};
    Config             pending_config;

    void pushMetrics(int iter, float gl, float dl, float rw,
                     const CYManifold& best_m, int max_hist) {
        std::lock_guard<std::mutex> lk(metrics_mutex);
        iter_hist.push_back(iter);
        gen_loss_hist.push_back(gl);
        disc_loss_hist.push_back(dl);
        reward_hist.push_back(rw);
        while ((int)iter_hist.size() > max_hist) {
            iter_hist.pop_front(); gen_loss_hist.pop_front();
            disc_loss_hist.pop_front(); reward_hist.pop_front();
        }
        best_manifolds.push_back(best_m);
        std::sort(best_manifolds.begin(), best_manifolds.end(),
            [](const CYManifold& a, const CYManifold& b){ return a.reward > b.reward; });
        if ((int)best_manifolds.size() > 500) best_manifolds.pop_back();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// TrainingLoop
// ─────────────────────────────────────────────────────────────────────────────
class TrainingLoop {
public:
    TrainingLoop(TrainingState& state, const Config& cfg, ReplayBuffer& buf);
    ~TrainingLoop();

    void run();

private:
    TrainingState& state_;
    Config         cfg_;
    ReplayBuffer&  replay_;
    torch::Device  device_;

    void reinit();               // full rebuild: networks, optimizers, reward fn — WIPES WEIGHTS
    void refreshLightweight();   // reward/lr/checkpoint-dir tweaks only — PRESERVES WEIGHTS
    std::tuple<float,float,float> step(int iter);
    bool maybeReloadConfig();
    void doSave(int iter);   // performs a checkpoint save

    // Anti-stagnation tracking
    int   no_improve_count_ = 0;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};
