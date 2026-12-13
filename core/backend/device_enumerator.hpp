#pragma once

#include <cstdint>
#include <vector>

#include "svz_api.h"

namespace svz {

// Enumerate GPU adapters: DXGI on Windows, NVIDIA CUDA driver API on Linux.
// Software adapters and duplicate-LUID mirroring entries are filtered out on
// Windows (report §5.4).
std::vector<svz_device_info_t> enumerate_devices();

}  // namespace svz
