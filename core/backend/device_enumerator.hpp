#pragma once

#include <cstdint>
#include <vector>

#include "svz_api.h"

namespace svz {

// Enumerate DXGI adapters (§3.3): name, vendor id, VRAM, integrated flag.
// Software adapters (Basic Render / WARP) and duplicate-LUID mirroring entries
// are filtered out (report §5.4).
std::vector<svz_device_info_t> enumerate_devices();

}  // namespace svz
