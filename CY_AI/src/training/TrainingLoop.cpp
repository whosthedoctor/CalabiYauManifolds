#include "training/TrainingLoop.h"
#include "training/CheckpointManager.h"
#include "nn/Networks.h"
#include "rl/RewardFunction.h"
#include "utils/Logger.h"
#include "utils/MathUtils.h"
#include <chrono>
#include <thread>
#include <algorithm>
#include <numeric>
#include <filesystem>

namespace fs = std::filesystem;

// ─────────────────────────────────────────────────────────────────────────────
struct TrainingLoop::Impl {
    Generator     gen{nullptr};
    Discriminator disc{nullptr};
    Critic        critic{nullptr};

    std::unique_ptr<torch::optim::Adam> opt_gen;
    std::unique_ptr<torch::optim::Adam> opt_disc;
    std::unique_ptr<torch::optim::Adam> opt_critic;

    std::unique_ptr<RewardFunction>    reward_fn;
    std::unique_ptr<CheckpointManager> ckpt;

    int    output_dim = 0;
    Config cfg;
    torch::Device device{torch::kCPU};
};

// ─────────────────────────────────────────────────────────────────────────────
TrainingLoop::TrainingLoop(TrainingState& state, const Config& cfg,
                           ReplayBuffer& buf)
    : state_(state), cfg_(cfg), replay_(buf),
      device_(selectDevice()), impl_(std::make_unique<Impl>())
{
    impl_->cfg    = cfg_;
    impl_->device = device_;
    {
        std::lock_guard<std::mutex> lk(state_.metrics_mutex);
        state_.device_name = [&]{
            if (device_.type() == torch::kMPS)  return std::string("MPS (Apple Silicon)");
            if (device_.type() == torch::kCUDA) return std::string("CUDA");
            return std::string("CPU");
        }();
    }
    LOG_INFO("Device: ", state_.device_name);

    impl_->ckpt = std::make_unique<CheckpointManager>(cfg_.checkpoint_dir);
    {
        std::lock_guard<std::mutex> lk(state_.ckpt_mutex);
        state_.checkpoint_dir    = cfg_.checkpoint_dir;
        state_.checkpoint_exists = impl_->ckpt->exists();
    }
    reinit();
}

TrainingLoop::~TrainingLoop() = default;

// ─────────────────────────────────────────────────────────────────────────────
void TrainingLoop::reinit() {
    auto& I      = *impl_;
    I.cfg        = cfg_;
    I.output_dim = cyOutputDim(cfg_.h11_max);

    I.gen    = Generator(cfg_.latent_dim, I.output_dim);
    I.disc   = Discriminator(I.output_dim);
    I.critic = Critic(cfg_.latent_dim);
    I.gen->to(device_);
    I.disc->to(device_);
    I.critic->to(device_);

    // Pre-clip discriminator — prevents 270k initial spike from Xavier init
    {
        torch::NoGradGuard ng;
        for (auto& p : I.disc->parameters())
            p.data().clamp_(-0.05f, 0.05f);
    }

    auto adam_g = torch::optim::AdamOptions(cfg_.lr_gen).betas({0.5, 0.9});
    auto adam_d = torch::optim::AdamOptions(cfg_.lr_disc).betas({0.5, 0.9});
    auto adam_c = torch::optim::AdamOptions(cfg_.lr_critic).betas({0.9, 0.999});

    I.opt_gen   = std::make_unique<torch::optim::Adam>(I.gen->parameters(),    adam_g);
    I.opt_disc  = std::make_unique<torch::optim::Adam>(I.disc->parameters(),   adam_d);
    I.opt_critic= std::make_unique<torch::optim::Adam>(I.critic->parameters(), adam_c);

    I.reward_fn = std::make_unique<RewardFunction>(cfg_, device_);
    I.ckpt      = std::make_unique<CheckpointManager>(cfg_.checkpoint_dir);

    LOG_INFO("Networks initialised. output_dim=", I.output_dim,
             " latent=", cfg_.latent_dim, " h11_max=", cfg_.h11_max);
}

// ─────────────────────────────────────────────────────────────────────────────
bool TrainingLoop::maybeReloadConfig() {
    if (!state_.config_dirty.load()) return false;

    Config new_cfg;
    {
        std::lock_guard<std::mutex> lk(state_.config_mutex);
        new_cfg = state_.pending_config;
        state_.config_dirty.store(false);
    }

    // output_dim depends on h11_max/h21_max; latent_dim sizes the gen/critic
    // input. Only these actually require fresh (incompatibly-shaped) networks.
    // Every OTHER field (reward weights, lambda_*, learning rates, disc_steps_
    // per_gen, checkpoint_dir, ...) used to trigger the same full reinit(),
    // silently discarding all un-checkpointed training progress for something
    // as small as a reward-weight tweak. That's fixed below.
    bool arch_changed = (new_cfg.h11_max    != cfg_.h11_max) ||
                         (new_cfg.h21_max    != cfg_.h21_max) ||
                         (new_cfg.latent_dim != cfg_.latent_dim);

    cfg_ = new_cfg;

    if (arch_changed) {
        LOG_WARN("h11_max/h21_max/latent_dim changed (", cfg_.h11_max, "/",
                 cfg_.h21_max, "/", cfg_.latent_dim, ") — this changes the "
                 "network's output shape. Reinitialising ALL weights and "
                 "optimizer state from scratch; any checkpoint on disk was "
                 "saved for the OLD shape and will NOT be reloaded "
                 "automatically. If you want to keep it, change checkpoint_dir "
                 "before doing this on a live run so you don't overwrite it.");
        reinit();
    } else {
        LOG_INFO("Config updated (no architecture change) — refreshing reward "
                 "function / learning rates in place; network weights and "
                 "optimizer momentum are preserved.");
        refreshLightweight();
    }
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Apply a config change that does NOT alter network shape, without touching
// existing weights or Adam moment buffers. Resetting those on every minor
// config tweak reintroduces exactly the cold-start problem this project
// already solved once for checkpoint loads (see run()'s optimizer-state
// loading comment) — so we deliberately avoid it here too.
// ─────────────────────────────────────────────────────────────────────────────
void TrainingLoop::refreshLightweight() {
    auto& I = *impl_;
    I.cfg = cfg_;

    // RewardFunction is stateless beyond a few small index tensors — always
    // cheap and safe to rebuild, so reward_w_*, lambda_gan, lambda_topo_*,
    // disc_steps_per_gen etc. take effect on the very next step().
    I.reward_fn = std::make_unique<RewardFunction>(cfg_, device_);

    auto setLr = [](torch::optim::Adam& opt, float lr) {
        for (auto& group : opt.param_groups())
            static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
    };
    setLr(*I.opt_gen,    cfg_.lr_gen);
    setLr(*I.opt_disc,   cfg_.lr_disc);
    setLr(*I.opt_critic, cfg_.lr_critic);

    if (cfg_.checkpoint_dir != I.ckpt->dir()) {
        I.ckpt = std::make_unique<CheckpointManager>(cfg_.checkpoint_dir);
        std::lock_guard<std::mutex> lk(state_.ckpt_mutex);
        state_.checkpoint_dir    = cfg_.checkpoint_dir;
        state_.checkpoint_exists = I.ckpt->exists();
    }

    LOG_INFO("Live config refresh applied. lr_gen=", cfg_.lr_gen,
             " lr_disc=", cfg_.lr_disc, " lr_critic=", cfg_.lr_critic,
             " lambda_gan=", cfg_.lambda_gan,
             " disc_steps_per_gen=", cfg_.disc_steps_per_gen,
             " lambda_topo_diversity=", cfg_.lambda_topo_diversity,
             " lambda_topo_novelty=", cfg_.lambda_topo_novelty);
}

// ─────────────────────────────────────────────────────────────────────────────
// Save network weights, replay buffer AND optimizer states.
// Saving optimizer states is critical — without them, the Adam first/second
// moments reset to zero on reload, causing an ~6x oversized first gradient
// step that can push near-optimal weights off the 30+ reward ridge.
// ─────────────────────────────────────────────────────────────────────────────
void TrainingLoop::doSave(int iter) {
    auto& I = *impl_;

    // Save networks + replay buffer via CheckpointManager
    I.ckpt->save(*I.gen, *I.disc, *I.critic, replay_,
                 iter,
                 state_.best_reward.load(),
                 state_.n_sm_candidates.load(),
                 device_);

    // Save optimizer states alongside the checkpoint
    const std::string dir = cfg_.checkpoint_dir;
    try {
        {
            torch::serialize::OutputArchive arc;
            I.opt_gen->save(arc);
            arc.save_to(dir + "/opt_gen.pt");
        }
        {
            torch::serialize::OutputArchive arc;
            I.opt_critic->save(arc);
            arc.save_to(dir + "/opt_critic.pt");
        }
        LOG_INFO("Optimizer states saved → ", dir);
    } catch (const std::exception& e) {
        LOG_WARN("Could not save optimizer states: ", e.what());
    }

    {
        std::lock_guard<std::mutex> lk(state_.ckpt_mutex);
        state_.last_save_ms   = I.ckpt->lastSaveTime();
        state_.last_save_iter = I.ckpt->lastSaveIter();
        state_.checkpoint_exists = true;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
std::tuple<float,float,float> TrainingLoop::step(int iter) {
    auto& I = *impl_;
    int  B  = cfg_.batch_size;
    bool phase2 = (iter >= cfg_.bootstrap_iters) &&
                  replay_.ready(cfg_.min_buffer_size);

    auto z = torch::randn({B, cfg_.latent_dim}, device_);

    // ── Discriminator update (Phase 2 only, skipped when disc_steps_per_gen=0) ──
    const bool use_gp = (device_.type() == torch::kCUDA);
    float disc_loss_val = 0.f;

    if (phase2 && cfg_.disc_steps_per_gen > 0) {
        for (int ds = 0; ds < cfg_.disc_steps_per_gen; ++ds) {
            auto z_d  = torch::randn({B, cfg_.latent_dim}, device_);
            auto fake = I.gen->forward(z_d).detach();
            auto real = replay_.sample(B, device_);
            if (!real.defined() || real.size(0) < 2) continue;
            if (real.size(0) < B) {
                int pad = B - (int)real.size(0);
                real = torch::cat({real, real.slice(0, 0, pad)}, 0);
            }
            auto d_fake = I.disc->forward(fake);
            auto d_real = I.disc->forward(real);
            torch::Tensor loss_d;
            if (use_gp) {
                auto gp = gradientPenalty(I.disc, real, fake);
                loss_d  = d_fake.mean() - d_real.mean() + cfg_.lambda_gp * gp;
            } else {
                loss_d = d_fake.mean() - d_real.mean();
            }
            I.opt_disc->zero_grad();
            loss_d.backward();
            torch::nn::utils::clip_grad_norm_(I.disc->parameters(), 1.0);
            I.opt_disc->step();
            if (!use_gp) applyWeightClipping(I.disc, 0.05f);
            disc_loss_val += loss_d.item<float>();
        }
        disc_loss_val /= (float)cfg_.disc_steps_per_gen;
    }

    // ── Generator update ─────────────────────────────────────────────────────
    auto manifolds = I.gen->forward(z);
    auto rewards   = I.reward_fn->computeBatch(manifolds);

    auto loss_rl  = -rewards.mean() * cfg_.lambda_rl;
    auto batch_var= (manifolds - manifolds.mean(0, true)).pow(2).mean();
    auto loss_div = -cfg_.lambda_diversity * batch_var;

    torch::Tensor loss_nov = torch::zeros({1}, device_);
    if (replay_.size() >= 16) {
        int n_buf  = std::min(64, replay_.size());
        auto buf   = replay_.sample(n_buf, device_).detach();
        auto diffs = manifolds.unsqueeze(1) - buf.unsqueeze(0);
        auto sq_d  = diffs.pow(2).sum(-1);
        auto min_d = std::get<0>(sq_d.min(1));
        loss_nov   = -cfg_.lambda_novelty * min_d.mean();
    }

    // ── Topology-specific diversity pressure ─────────────────────────────────
    // loss_div/loss_nov above act on the FULL raw output vector (~178 dims for
    // h11_max=8), of which (h11,h21) are only 2. The generator can satisfy
    // that pressure almost entirely through the much higher-dimensional
    // bundle/moduli/intersection-number space — producing many distinct SM
    // candidates while quietly collapsing onto a single (h11,h21) topology.
    // Score topology diversity/novelty explicitly so that collapse actually
    // costs the generator something.
    //
    // Uses decodeTopologyNormalized (NOT decodeTopology): h11 lives in
    // ~[1,h11_max] and h21 in ~[0,h21_max], and h21_max can be >20x h11_max
    // (e.g. 200 vs 8 in this config). Combining raw-scale values into one
    // variance/distance number lets h21 dominate almost entirely, leaving
    // h11 — the dimension actually observed collapsing — with negligible
    // gradient signal. Normalizing each to ~[0,1] first fixes that.
    auto topo     = I.reward_fn->decodeTopologyNormalized(manifolds);      // [B,2], ~[0,1] each
    auto topo_var = (topo - topo.mean(0, true)).pow(2).mean();
    auto loss_topo_div = -cfg_.lambda_topo_diversity * topo_var;

    torch::Tensor loss_topo_nov = torch::zeros({1}, device_);
    if (replay_.size() >= 16) {
        int n_buf     = std::min(64, replay_.size());
        auto buf      = replay_.sample(n_buf, device_).detach();
        auto buf_topo = I.reward_fn->decodeTopologyNormalized(buf);        // [n_buf,2]
        auto diffs    = topo.unsqueeze(1) - buf_topo.unsqueeze(0);     // [B,n_buf,2]
        auto sq_d     = diffs.pow(2).sum(-1);
        auto min_d    = std::get<0>(sq_d.min(1));
        loss_topo_nov = -cfg_.lambda_topo_novelty * min_d.mean();
    }

    torch::Tensor loss_gan = torch::zeros({1}, device_);
    if (phase2 && cfg_.lambda_gan > 0.0f) {
        auto d_fake_g = I.disc->forward(manifolds);
        loss_gan = -d_fake_g.mean() * cfg_.lambda_gan;
    }

    auto loss_g = loss_rl + loss_div + loss_nov + loss_gan
                + loss_topo_div + loss_topo_nov;
    I.opt_gen->zero_grad();
    loss_g.backward();
    torch::nn::utils::clip_grad_norm_(I.gen->parameters(), 1.0);
    I.opt_gen->step();

    // ── Critic update ─────────────────────────────────────────────────────────
    {
        auto v      = I.critic->forward(z.detach()).squeeze(-1);
        auto loss_v = torch::mse_loss(v, rewards.detach());
        I.opt_critic->zero_grad();
        loss_v.backward();
        I.opt_critic->step();
    }

    // ── Replay buffer ──────────────────────────────────────────────────────────
    {
        auto rw_cpu = rewards.detach().cpu();
        auto mn_cpu = manifolds.detach().cpu();
        for (int i = 0; i < B; ++i) {
            float r = rw_cpu[i].item<float>();
            if (r >= cfg_.replay_threshold)
                replay_.push(mn_cpu[i], r);
        }
    }
    state_.buffer_size.store(replay_.size());

    return { loss_g.item<float>(), disc_loss_val, rewards.mean().item<float>() };
}

// ─────────────────────────────────────────────────────────────────────────────
void TrainingLoop::run() {
    state_.is_running.store(true);
    state_.should_stop.store(false);
    LOG_INFO("Training loop started.");

    auto& I = *impl_;

    // ── Try to load checkpoint ────────────────────────────────────────────────
    int   loaded_iter   = 0;
    float loaded_reward = -1e9f;
    int   loaded_sm     = 0;

    if (I.ckpt->exists()) {
        LOG_INFO("Found checkpoint in '", cfg_.checkpoint_dir, "' — loading...");
        bool ok = I.ckpt->load(*I.gen, *I.disc, *I.critic, replay_,
                               loaded_iter, loaded_reward, loaded_sm, device_);
        if (ok) {
            state_.iteration.store(loaded_iter);
            state_.best_reward.store(loaded_reward);
            state_.n_sm_candidates.store(loaded_sm);

            // ── Load optimizer states ─────────────────────────────────────────
            // This is the critical step that prevents the Adam cold-start
            // problem: without saved momentum, the first gradient step after
            // reload uses an effective LR ~6x too large, destroying near-
            // optimal weights refined over millions of iterations.
            const std::string dir = cfg_.checkpoint_dir;
            try {
                if (fs::exists(dir + "/opt_gen.pt")) {
                    torch::serialize::InputArchive arc;
                    arc.load_from(dir + "/opt_gen.pt");
                    I.opt_gen->load(arc);
                    LOG_INFO("Generator optimizer state loaded.");
                }
                if (fs::exists(dir + "/opt_critic.pt")) {
                    torch::serialize::InputArchive arc;
                    arc.load_from(dir + "/opt_critic.pt");
                    I.opt_critic->load(arc);
                    LOG_INFO("Critic optimizer state loaded.");
                }
            } catch (const std::exception& e) {
                LOG_WARN("Could not load optimizer states (will use fresh Adam): ", e.what());
            }

            LOG_INFO("Resumed from iteration ", loaded_iter);
        }
    } else {
        LOG_INFO("No checkpoint found — starting fresh.");
    }

    int iter = state_.iteration.load();

    while (!state_.should_stop.load()) {
        if (state_.should_pause.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        maybeReloadConfig();

        if (state_.save_requested.exchange(false)) {
            LOG_INFO("Manual save requested...");
            doSave(iter);
        }

        auto [gl, dl, rw] = step(iter);

        int new_phase = (iter >= cfg_.bootstrap_iters &&
                         replay_.ready(cfg_.min_buffer_size)) ? 2 : 1;
        state_.phase.store(new_phase);

        float cur_best = state_.best_reward.load();
        bool  new_record = rw > cur_best;
        if (new_record) state_.best_reward.store(rw);

        // ── Anti-stagnation ───────────────────────────────────────────────────
        // Track against the TRUE all-time-best (state_.best_reward), which only
        // moves on a genuine new record. Previously this compared against the
        // raw per-batch `rw` with a 0.01 margin — but `rw` is rewards.mean()
        // over the whole batch, the same noisy value plotted in "Mean Reward
        // Per Batch" (a ~3-point-wide band). Random noise routinely exceeded
        // that 0.01 margin, resetting no_improve_count_ almost every iteration,
        // so the perturbation below could go hundreds of thousands of
        // iterations without ever firing despite a genuine plateau.
        if (new_record) {
            no_improve_count_ = 0;
        } else {
            ++no_improve_count_;
        }
        if (no_improve_count_ >= cfg_.stagnation_threshold) {
            LOG_INFO("Stagnation detected (", no_improve_count_,
                     " iters flat at iter=", iter, ") — applying gentle perturbation");
            {
                torch::NoGradGuard ng;
                for (auto& p : I.gen->parameters())
                    p.data() += torch::randn_like(p) * cfg_.perturbation_scale;
            }
            no_improve_count_ = 0;
        }

        // ── Auto-save ─────────────────────────────────────────────────────────
        if (cfg_.save_every_n > 0 && iter > 0 && iter % cfg_.save_every_n == 0) {
            doSave(iter);
        }

        // ── Logging ───────────────────────────────────────────────────────────
        if (iter % cfg_.log_every_n == 0) {
            CYManifold best_m;
            {
                torch::NoGradGuard ng;
                auto z_e = torch::randn({cfg_.batch_size, cfg_.latent_dim}, device_);
                auto m_e = I.gen->forward(z_e);
                auto r_e = I.reward_fn->computeBatch(m_e);
                int  bi  = (int)r_e.argmax().item<int64_t>();
                best_m   = I.reward_fn->decode(m_e[bi].cpu(), iter);
                if (best_m.sm_candidate()) state_.n_sm_candidates++;
            }
            LOG_INFO("iter=", iter,
                     " phase=", state_.phase.load(),
                     " gen_loss=", gl,
                     " disc_loss=", (cfg_.disc_steps_per_gen > 0 ? std::to_string(dl) : std::string("N/A")),
                     " reward=", rw,
                     " buffer=", replay_.size(),
                     " best_reward=", state_.best_reward.load());
            state_.pushMetrics(iter, gl, dl, rw, best_m, cfg_.metrics_history_len);
        }

        state_.iteration.store(++iter);
    }

    // ── Save on stop ──────────────────────────────────────────────────────────
    LOG_INFO("Training stopping — saving checkpoint...");
    doSave(iter);
    state_.is_running.store(false);
    LOG_INFO("Training loop stopped. Checkpoint saved.");
}
