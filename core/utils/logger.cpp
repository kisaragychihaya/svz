#include "logger.hpp"

#include <array>

namespace svz {

namespace {
std::mutex            g_log_mutex;
LogCallback           g_log_cb       = nullptr;
void*                 g_log_userdata = nullptr;
thread_local std::string g_last_error;
}  // namespace

void set_log_callback(LogCallback cb, void* user_data) {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    g_log_cb       = cb;
    g_log_userdata = user_data;
}

void log_message(svz_log_level_t level, const char* fmt, ...) {
    std::array<char, 1024> buf{};
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf.data(), buf.size() - 1, fmt, args);
    va_end(args);

    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (g_log_cb) {
        g_log_cb(level, buf.data(), g_log_userdata);
    } else {
        const char* tag = level == SVZ_LOG_TRACE ? "TRACE"
                        : level == SVZ_LOG_INFO  ? "INFO"
                        : level == SVZ_LOG_WARN  ? "WARN"
                                                 : "ERROR";
        std::fprintf(stderr, "[svz:%s] %s\n", tag, buf.data());
    }
    if (level == SVZ_LOG_ERROR) {
        g_last_error = buf.data();
    }
}

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

const std::string& last_error() {
    return g_last_error;
}

}  // namespace svz
