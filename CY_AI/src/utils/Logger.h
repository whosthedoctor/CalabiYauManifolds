#pragma once
#include <iostream>
#include <sstream>
#include <mutex>
#include <chrono>
#include <iomanip>
#include <string>

class Logger {
public:
    enum class Level { DEBUG, INFO, WARN, ERROR };

    static Logger& get() {
        static Logger instance;
        return instance;
    }

    void setLevel(Level lvl) { min_level_ = lvl; }

    template<typename... Args>
    void log(Level lvl, Args&&... args) {
        if (lvl < min_level_) return;
        std::lock_guard<std::mutex> lock(mtx_);
        auto now = std::chrono::system_clock::now();
        auto t   = std::chrono::system_clock::to_time_t(now);
        std::ostringstream ss;
        ss << "[" << std::put_time(std::localtime(&t), "%H:%M:%S") << "] "
           << levelTag(lvl) << " ";
        (ss << ... << std::forward<Args>(args));
        std::cout << ss.str() << "\n" << std::flush;
    }

    template<typename... Args> void info (Args&&... a){ log(Level::INFO,  std::forward<Args>(a)...); }
    template<typename... Args> void warn (Args&&... a){ log(Level::WARN,  std::forward<Args>(a)...); }
    template<typename... Args> void error(Args&&... a){ log(Level::ERROR, std::forward<Args>(a)...); }
    template<typename... Args> void debug(Args&&... a){ log(Level::DEBUG, std::forward<Args>(a)...); }

private:
    Logger() = default;
    std::mutex mtx_;
    Level min_level_ = Level::INFO;

    static const char* levelTag(Level l) {
        switch(l) {
            case Level::DEBUG: return "[DEBUG]";
            case Level::INFO:  return "[INFO] ";
            case Level::WARN:  return "[WARN] ";
            case Level::ERROR: return "[ERROR]";
        }
        return "";
    }
};

#define LOG_INFO(...)  Logger::get().info(__VA_ARGS__)
#define LOG_WARN(...)  Logger::get().warn(__VA_ARGS__)
#define LOG_ERROR(...) Logger::get().error(__VA_ARGS__)
#define LOG_DEBUG(...) Logger::get().debug(__VA_ARGS__)
