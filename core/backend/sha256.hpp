#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace svz {

// Minimal SHA-256 (FIPS 180-4) for manifest model integrity checks.
class Sha256 {
public:
    Sha256();
    void update(const uint8_t* data, size_t len);
    std::vector<uint8_t> digest();  // 32 bytes

private:
    uint32_t h_[8];
    uint64_t total_len_ = 0;
    uint8_t  block_[64];
    size_t   block_len_ = 0;
};

std::string sha256_hex_file(const std::string& path);

}  // namespace svz
