#include "training/CheckpointManager.h"
#include "utils/Logger.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <chrono>
#include <filesystem>

namespace fs = std::filesystem;

// ─────────────────────────────────────────────────────────────────────────────
CheckpointManager::CheckpointManager(const std::string& dir) : dir_(dir) {
    fs::create_directories(dir_);
}

std::string CheckpointManager::path(const std::string& f) const {
    return dir_ + "/" + f;
}

bool CheckpointManager::exists() const {
    return fs::exists(path("state.json"));
}

// ─── Static helpers ──────────────────────────────────────────────────────────
void CheckpointManager::saveModule(torch::nn::Module& m, const std::string& p) {
    torch::serialize::OutputArchive arc;
    m.save(arc);
    arc.save_to(p);
}

void CheckpointManager::loadModule(torch::nn::Module& m, const std::string& p) {
    if (!fs::exists(p)) return;
    torch::serialize::InputArchive arc;
    arc.load_from(p);
    m.load(arc);
}

// ─────────────────────────────────────────────────────────────────────────────
// Save
// ─────────────────────────────────────────────────────────────────────────────
void CheckpointManager::save(torch::nn::Module& gen,
                             torch::nn::Module& disc,
                             torch::nn::Module& critic,
                             const ReplayBuffer& replay,
                             int                 iteration,
                             float               best_reward,
                             int                 sm_candidates,
                             torch::Device       device) {
    try {
        // Move networks to CPU for portable saving
        gen.to(torch::kCPU);
        disc.to(torch::kCPU);
        critic.to(torch::kCPU);

        saveModule(gen,    path("generator.pt"));
        saveModule(disc,   path("discriminator.pt"));
        saveModule(critic, path("critic.pt"));

        // Move back to training device
        gen.to(device);
        disc.to(device);
        critic.to(device);

        // Replay buffer
        auto [manifolds, rewards] = replay.exportAll();
        if (manifolds.defined() && manifolds.size(0) > 0) {
            torch::save(manifolds, path("replay_manifolds.pt"));
            torch::save(rewards,   path("replay_rewards.pt"));
        }

        // Scalar state
        int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        nlohmann::json j;
        j["iteration"]     = iteration;
        j["best_reward"]   = best_reward;
        j["sm_candidates"] = sm_candidates;
        j["saved_at_ms"]   = now_ms;
        j["replay_size"]   = replay.size();

        std::ofstream f(path("state.json"));
        f << j.dump(2);

        last_save_ms_   = now_ms;
        last_save_iter_ = iteration;

        LOG_INFO("Checkpoint saved → ", dir_,
                 "  iter=", iteration,
                 "  buffer=", replay.size());

    } catch (const std::exception& e) {
        LOG_ERROR("Checkpoint save failed: ", e.what());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Load
// ─────────────────────────────────────────────────────────────────────────────
bool CheckpointManager::load(torch::nn::Module& gen,
                             torch::nn::Module& disc,
                             torch::nn::Module& critic,
                             ReplayBuffer&  replay,
                             int&           iteration,
                             float&         best_reward,
                             int&           sm_candidates,
                             torch::Device  device) {
    if (!exists()) return false;
    try {
        // Load networks on CPU first, then move to device
        gen.to(torch::kCPU);
        disc.to(torch::kCPU);
        critic.to(torch::kCPU);

        loadModule(gen,    path("generator.pt"));
        loadModule(disc,   path("discriminator.pt"));
        loadModule(critic, path("critic.pt"));

        gen.to(device);
        disc.to(device);
        critic.to(device);

        // Replay buffer
        if (fs::exists(path("replay_manifolds.pt")) &&
            fs::exists(path("replay_rewards.pt"))) {
            torch::Tensor manifolds, rewards;
            torch::load(manifolds, path("replay_manifolds.pt"));
            torch::load(rewards,   path("replay_rewards.pt"));
            replay.importAll(manifolds.cpu(), rewards.cpu());
        }

        // Scalar state
        std::ifstream f(path("state.json"));
        nlohmann::json j;
        f >> j;
        iteration     = j.value("iteration",     0);
        best_reward   = j.value("best_reward",   0.0f);
        sm_candidates = j.value("sm_candidates", 0);

        LOG_INFO("Checkpoint loaded ← ", dir_,
                 "  iter=", iteration,
                 "  buffer=", replay.size(),
                 "  best_reward=", best_reward);
        return true;

    } catch (const std::exception& e) {
        LOG_ERROR("Checkpoint load failed: ", e.what());
        return false;
    }
}
