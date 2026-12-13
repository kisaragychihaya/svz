import ctypes
import ctypes.wintypes as w
import uuid


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str):
        u = uuid.UUID(s)
        return cls(
            u.time_low,
            u.time_mid,
            u.time_hi_version,
            (ctypes.c_ubyte * 8)(*u.bytes[8:]),
        )


class LUID(ctypes.Structure):
    _fields_ = [("LowPart", w.DWORD), ("HighPart", w.LONG)]


class DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", w.WCHAR * 128),
        ("VendorId", w.UINT),
        ("DeviceId", w.UINT),
        ("SubSysId", w.UINT),
        ("Revision", w.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", LUID),
        ("Flags", w.UINT),
    ]


def _vtable_fn(obj_ptr, index, restype, *argtypes):
    vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value
    fn_addr = ctypes.cast(vtable + index * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)).contents.value
    return ctypes.WINFUNCTYPE(restype, *argtypes)(fn_addr)


def enumerate_adapters():
    dxgi = ctypes.WinDLL("dxgi")
    iid_factory1 = GUID.from_str("770AAE78-F26F-4DBA-A829-253C83D1B387")
    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    if hr != 0:
        raise OSError(f"CreateDXGIFactory1 failed: {hr:#x}")

    # IDXGIFactory1 vtable: 0..2 IUnknown, 3..6 IDXGIObject,
    # 7 EnumAdapters, 8 MakeWindowAssociation, 9 GetWindowAssociation,
    # 10 CreateSwapChain, 11 CreateSoftwareAdapter, 12 EnumAdapters1
    enum_adapters1 = _vtable_fn(factory, 12, ctypes.c_long, ctypes.c_void_p, w.UINT, ctypes.POINTER(ctypes.c_void_p))
    release_factory = _vtable_fn(factory, 2, w.ULONG, ctypes.c_void_p)

    adapters = []
    idx = 0
    while True:
        adapter = ctypes.c_void_p()
        hr = enum_adapters1(factory, idx, ctypes.byref(adapter))
        if hr != 0 or not adapter:
            break
        # IDXGIAdapter1 vtable: 0..2 IUnknown, 3..6 IDXGIObject,
        # 7 EnumOutputs, 8 GetDesc, 9 CheckInterfaceSupport, 10 GetDesc1
        get_desc1 = _vtable_fn(adapter, 10, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))
        release_adapter = _vtable_fn(adapter, 2, w.ULONG, ctypes.c_void_p)
        desc = DXGI_ADAPTER_DESC1()
        if get_desc1(adapter, ctypes.byref(desc)) == 0:
            adapters.append(
                {
                    "index": idx,
                    "name": desc.Description.strip(),
                    "vendor_id": f"0x{desc.VendorId:04X}",
                    "device_id": f"0x{desc.DeviceId:04X}",
                    "dedicated_vram_mb": round(desc.DedicatedVideoMemory / (1024 * 1024), 1),
                    "shared_mem_mb": round(desc.SharedSystemMemory / (1024 * 1024), 1),
                    "luid": f"{desc.AdapterLuid.HighPart:08x}-{desc.AdapterLuid.LowPart:08x}",
                    "software": bool(desc.Flags & 0x2),
                }
            )
        release_adapter(adapter)
        idx += 1
    release_factory(factory)
    return adapters


if __name__ == "__main__":
    for a in enumerate_adapters():
        print(a)
