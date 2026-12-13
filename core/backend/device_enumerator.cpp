#include "device_enumerator.hpp"

#ifdef _WIN32
#include <dxgi.h>
#include <wrl/client.h>
#include <cstring>
#include <string>
#endif

namespace svz {

std::vector<svz_device_info_t> enumerate_devices() {
    std::vector<svz_device_info_t> out;
#ifdef _WIN32
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        return out;
    }
    UINT i = 0;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    while (factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND) {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            const bool no_vram     = desc.DedicatedVideoMemory == 0;
            if (!is_software && !no_vram) {
                svz_device_info_t info{};
                info.struct_size = sizeof(info);
                info.device_id = (int32_t)i;
                info.vendor_id = desc.VendorId;
                info.dedicated_vram_bytes = (uint64_t)desc.DedicatedVideoMemory;
                info.is_integrated = desc.DedicatedVideoMemory < (256ull << 20) ? 1 : 0;
                switch (desc.VendorId) {
                    case 0x10DE:  // NVIDIA
                        info.recommended_backend = SVZ_BACKEND_CUDA;
                        break;
                    case 0x8086:  // Intel: Arc / Iris / NPU are OpenVINO's home turf
                        info.recommended_backend = SVZ_BACKEND_OPENVINO;
                        break;
                    default:  // AMD and anything else with a DX12 driver
                        info.recommended_backend = SVZ_BACKEND_DIRECTML;
                        break;
                }
                char name[128] = {0};
                std::wstring wname(desc.Description);
                WideCharToMultiByte(CP_UTF8, 0, wname.c_str(), -1, name, sizeof(name) - 1,
                                    nullptr, nullptr);
                std::memcpy(info.name, name, sizeof(name));
                out.push_back(info);
            }
        }
        ++i;
    }
    // Some iGPUs report one mirror adapter per output (distinct LUID, same
    // name); keep the first occurrence so GUI lists stay clean (report §5.4).
    std::vector<svz_device_info_t> deduped;
    for (const auto& d : out) {
        bool seen = false;
        for (const auto& k : deduped) {
            if (k.vendor_id == d.vendor_id && std::strcmp(k.name, d.name) == 0) {
                seen = true;
                break;
            }
        }
        if (!seen) deduped.push_back(d);
    }
    out = std::move(deduped);
#endif
    return out;
}

}  // namespace svz
