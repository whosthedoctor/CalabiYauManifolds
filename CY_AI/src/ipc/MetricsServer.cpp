#include "ipc/MetricsServer.h"
#include "utils/Logger.h"
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <chrono>

MetricsServer::MetricsServer(TrainingState& state, Config& cfg)
    : state_(state), cfg_(cfg) {}

std::string MetricsServer::buildStatusJson() const {
    nlohmann::json j;
    j["is_running"]      = state_.is_running.load();
    j["phase"]           = state_.phase.load();
    j["iteration"]       = state_.iteration.load();
    j["best_reward"]     = state_.best_reward.load();
    j["n_sm_candidates"] = state_.n_sm_candidates.load();
    j["buffer_size"]     = state_.buffer_size.load();
    {
        std::lock_guard<std::mutex> lk(state_.metrics_mutex);
        j["device"] = state_.device_name;
    }
    {
        std::lock_guard<std::mutex> lk(state_.ckpt_mutex);
        j["last_save_ms"]        = state_.last_save_ms;
        j["last_save_iter"]      = state_.last_save_iter;
        j["checkpoint_exists"]   = state_.checkpoint_exists;
        j["checkpoint_dir"]      = state_.checkpoint_dir;
    }
    return j.dump();
}

std::string MetricsServer::buildMetricsJson() const {
    nlohmann::json j;
    j["status"] = buildStatusJson();
    {
        std::lock_guard<std::mutex> lk(state_.metrics_mutex);
        j["gen_loss"]  = nlohmann::json::array();
        j["disc_loss"] = nlohmann::json::array();
        j["reward"]    = nlohmann::json::array();
        j["iterations"]= nlohmann::json::array();
        for (size_t i = 0; i < state_.iter_hist.size(); ++i) {
            j["gen_loss"].push_back(state_.gen_loss_hist[i]);
            j["disc_loss"].push_back(state_.disc_loss_hist[i]);
            j["reward"].push_back(state_.reward_hist[i]);
            j["iterations"].push_back(state_.iter_hist[i]);
        }
        j["best_manifolds"] = nlohmann::json::array();
        for (const auto& m : state_.best_manifolds)
            j["best_manifolds"].push_back(m.toJson());
    }
    return j.dump();
}

std::string MetricsServer::buildConfigJson() const {
    return cfg_.toJson().dump();
}

void MetricsServer::run(int port) {
    httplib::Server svr;
    running_ = true;

    auto cors = [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin",  "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
    };
    svr.set_post_routing_handler(cors);

    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin",  "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
        res.status = 200;
    });

    svr.Get("/status",  [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(buildStatusJson(),  "application/json");
    });
    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(buildMetricsJson(), "application/json");
    });
    svr.Get("/config",  [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(buildConfigJson(),  "application/json");
    });

    svr.Post("/config", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            auto j = nlohmann::json::parse(req.body);
            Config new_cfg = cfg_;
            new_cfg.fromJson(j);
            {
                std::lock_guard<std::mutex> lk(state_.config_mutex);
                state_.pending_config = new_cfg;
                state_.config_dirty.store(true);
                cfg_ = new_cfg;
            }
            try { new_cfg.save("config/config.json"); } catch(...) {}
            res.set_content(R"({"ok":true,"message":"Config queued"})", "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            nlohmann::json err = {{"ok",false},{"error",e.what()}};
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Post("/control", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            auto j   = nlohmann::json::parse(req.body);
            auto cmd = j.value("command", std::string(""));
            if      (cmd == "start")  { state_.should_stop.store(false); state_.should_pause.store(false); }
            else if (cmd == "pause")  { state_.should_pause.store(true); }
            else if (cmd == "resume") { state_.should_pause.store(false); }
            else if (cmd == "stop")   { state_.should_stop.store(true); }
            else {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"Unknown command"})", "application/json");
                return;
            }
            res.set_content(R"({"ok":true})", "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            nlohmann::json err = {{"ok",false},{"error",e.what()}};
            res.set_content(err.dump(), "application/json");
        }
    });

    // ── Checkpoint endpoints ─────────────────────────────────────────────────
    // POST /checkpoint/save  — request an immediate save from the training thread
    svr.Post("/checkpoint/save", [&](const httplib::Request&, httplib::Response& res) {
        if (!state_.is_running.load()) {
            res.status = 409;
            res.set_content(R"({"ok":false,"error":"Training not running"})", "application/json");
            return;
        }
        state_.save_requested.store(true);
        res.set_content(R"({"ok":true,"message":"Save queued for next iteration"})", "application/json");
    });

    // GET /checkpoint/status — returns checkpoint metadata
    svr.Get("/checkpoint/status", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j;
        {
            std::lock_guard<std::mutex> lk(state_.ckpt_mutex);
            j["exists"]        = state_.checkpoint_exists;
            j["dir"]           = state_.checkpoint_dir;
            j["last_save_ms"]  = state_.last_save_ms;
            j["last_save_iter"]= state_.last_save_iter;
        }
        j["save_every_n"]  = cfg_.save_every_n;
        res.set_content(j.dump(), "application/json");
    });

    LOG_INFO("HTTP metrics server listening on http://localhost:", port);
    svr.listen("0.0.0.0", port);
    running_ = false;
}

void MetricsServer::stop() { running_ = false; }
