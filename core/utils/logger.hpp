#pragma once

#include <cstdio>
#include <cstdarg>
#include <mutex>
#include <string>

#include "svz_api.h"

namespace svz {

using LogCallback = svz_log_callback_t;

void set_log_callback(LogCallback cb, void* user_data);
void log_message(svz_log_level_t level, const char* fmt, ...);
void set_last_error(const std::string& msg);
const std::string& last_error();

}  // namespace svz

#define SVZ_LOG_TRACE(...) svz::log_message(SVZ_LOG_TRACE, __VA_ARGS__)
#define SVZ_LOG_INFO(...)  svz::log_message(SVZ_LOG_INFO,  __VA_ARGS__)
#define SVZ_LOG_WARN(...)  svz::log_message(SVZ_LOG_WARN,  __VA_ARGS__)
#define SVZ_LOG_ERROR(...) svz::log_message(SVZ_LOG_ERROR, __VA_ARGS__)
