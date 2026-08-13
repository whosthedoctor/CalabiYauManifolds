#include <iostream>
#include <thread>
#include <stdexcept>
#include <csignal>
#include "config/Config.h"
#include "rl/ReplayBuffer.h"
#include "training/TrainingLoop.h"
#include "ipc/MetricsServer.h"
#include "utils/Logger.h"

// ─────────────────────────────────────────────────────────────────────────────
// Global stop flag (SIGINT / SIGTERM)
// ─────────────────────────────────────────────────────────────────────────────
static TrainingState* g_state_ptr = nullptr;

static void handleSignal(int) {
    if (g_state_ptr) {
        g_state_ptr->should_stop.store(true);
        LOG_INFO("Signal received — requesting stop...");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    std::signal(SIGINT,  handleSignal);
    std::signal(SIGTERM, handleSignal);

    // ── Load config ──────────────────────────────────────────────────────────
    std::string cfg_path = "config/config.json";
    if (argc > 1) cfg_path = argv[1];

    Config cfg;
    try {
        cfg = Config::load(cfg_path);
        LOG_INFO("Loaded config from: ", cfg_path);
    } catch (const std::exception& e) {
        LOG_WARN("Could not load config (", e.what(), ") — using defaults.");
    }

    // ── Shared state ─────────────────────────────────────────────────────────
    TrainingState state;
    g_state_ptr = &state;

    ReplayBuffer replay(cfg.max_buffer_size);

    // ── Training thread ───────────────────────────────────────────────────────
    TrainingLoop training(state, cfg, replay);
    std::thread  training_thread([&]() {
        try {
            training.run();
        } catch (const std::exception& e) {
            LOG_ERROR("Training thread exception: ", e.what());
            state.should_stop.store(true);
        }
    });

    // ── HTTP server thread ────────────────────────────────────────────────────
    MetricsServer http_server(state, cfg);
    std::thread   server_thread([&]() {
        try {
            http_server.run(cfg.http_port);
        } catch (const std::exception& e) {
            LOG_ERROR("HTTP server exception: ", e.what());
        }
    });

    LOG_INFO("CY-AI running.");
    LOG_INFO("  Dashboard backend: python3 web/backend/main.py");
    LOG_INFO("  Metrics endpoint:  http://localhost:", cfg.http_port, "/metrics");

    training_thread.join();
    server_thread.detach();   // httplib server will exit with the process

    LOG_INFO("Shutdown complete.");
    return 0;
}
