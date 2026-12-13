#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace svz {

// Single-producer single-consumer lock-free ring buffer for float PCM.
// push/write from the audio callback thread, pop/read from another; no locks.
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t capacity)
        : capacity_(capacity + 1), buf_(capacity_){}

    // Producer side
    size_t write(const float* src, size_t n) {
        const size_t wr = wr_.load(std::memory_order_relaxed);
        size_t rd = rd_.load(std::memory_order_acquire);
        size_t avail = (rd + capacity_ - wr - 1) % capacity_;
        n = n < avail ? n : avail;
        for (size_t i = 0; i < n; ++i) {
            buf_[(wr + i) % capacity_] = src[i];
        }
        wr_.store((wr + n) % capacity_, std::memory_order_release);
        return n;
    }

    // Consumer side
    size_t read(float* dst, size_t n) {
        const size_t rd = rd_.load(std::memory_order_relaxed);
        size_t wr = wr_.load(std::memory_order_acquire);
        size_t avail = (wr + capacity_ - rd) % capacity_;
        n = n < avail ? n : avail;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = buf_[(rd + i) % capacity_];
        }
        rd_.store((rd + n) % capacity_, std::memory_order_release);
        return n;
    }

    size_t available_read() const {
        size_t wr = wr_.load(std::memory_order_acquire);
        size_t rd = rd_.load(std::memory_order_acquire);
        return (wr + capacity_ - rd) % capacity_;
    }

    size_t available_write() const {
        size_t wr = wr_.load(std::memory_order_acquire);
        size_t rd = rd_.load(std::memory_order_acquire);
        return (rd + capacity_ - wr - 1) % capacity_;
    }

    void clear() {
        rd_.store(0, std::memory_order_release);
        wr_.store(0, std::memory_order_release);
    }

private:
    size_t                   capacity_;
    std::vector<float>       buf_;
    std::atomic<size_t>      rd_{0};
    std::atomic<size_t>      wr_{0};
};

}  // namespace svz
