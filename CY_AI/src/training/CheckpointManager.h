#pragma once
#include <torch/torch.h>
#include <string>
#include <cstdint>
#include "rl/ReplayBuffer.h"

// ─────────────────────────────────────────────────────────────────────────────
// CheckpointManager
//
// Saves and loads the full training state to/from disk so runs can be
// resumed after the process exits.
//
// Checkpoint layout (all inside checkpoint_dir/):
//
//   generator.pt        — Generator module weights (LibTorch archive)
//   discriminator.pt    — Discriminator module weights
//   critic.pt           — Critic module weights
//   replay_manifolds.pt — Replay buffer manifold tensors stacked [N, D]
//   replay_rewards.pt   — Replay buffer reward tensor [N]
//   state.json          — Scalar state (iteration, best_reward, sm_candidates)
//
// On startup the TrainingLoop checks for state.json; if it exists everything
// is loaded before the first training step.
// ─────────────────────────────────────────────────────────────────────────────
class CheckpointManager {
public:
    explicit CheckpointManager(const std::string& dir);

    // Returns true if a valid checkpoint exists in dir_.
    bool exists() const;

    // Save all networks, replay buffer and scalar state to dir_.
    // Networks are moved to CPU for saving then moved back to device.
    void save(torch::nn::Module& gen,
              torch::nn::Module& disc,
              torch::nn::Module& critic,
              const ReplayBuffer& replay,
              int              iteration,
              float            best_reward,
              int              sm_candidates,
              torch::Device    device);

    // Load everything from dir_. Returns false if no checkpoint found.
    // Networks are loaded on CPU then moved to device.
    bool load(torch::nn::Module& gen,
              torch::nn::Module& disc,
              torch::nn::Module& critic,
              ReplayBuffer&  replay,
              int&           iteration,
              float&         best_reward,
              int&           sm_candidates,
              torch::Device  device);

    // Accessors for status display
    std::string dir()          const { return dir_; }
    int64_t     lastSaveTime() const { return last_save_ms_; }
    int         lastSaveIter() const { return last_save_iter_; }

private:
    std::string dir_;
    int64_t     last_save_ms_  = 0;
    int         last_save_iter_= -1;

    std::string path(const std::string& filename) const;

    static void saveModule(torch::nn::Module& m, const std::string& p);
    static void loadModule(torch::nn::Module& m, const std::string& p);
};
