#pragma once
#include "training/TrainingLoop.h"
#include "config/Config.h"
#include <string>

class MetricsServer {
public:
    MetricsServer(TrainingState& state, Config& cfg);

    // Blocking — run in its own thread.
    void run(int port);

    // Signal the HTTP server to stop.
    void stop();

private:
    TrainingState& state_;
    Config&        cfg_;
    bool           running_ = false;

    std::string buildMetricsJson() const;
    std::string buildConfigJson()  const;
    std::string buildStatusJson()  const;
};
