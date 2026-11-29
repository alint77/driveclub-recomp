// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>

namespace VideoCore {

template <unsigned AddressBits, unsigned PageBits>
class TexturePageEpochs {
public:
    struct Range {
        std::uint32_t first{};
        std::uint32_t count{};
    };
    static constexpr std::uint32_t MaxCheckedPages = 64;

    [[nodiscard]] static constexpr Range Pages(std::uint64_t address, std::uint64_t size) {
        constexpr auto limit = std::uint64_t{1} << AddressBits;
        if (size == 0 || address >= limit || size > limit - address) {
            return {};
        }
        const auto first = address >> PageBits;
        const auto last = (address + size - 1) >> PageBits;
        return {static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(last - first + 1)};
    }

    [[nodiscard]] std::uint64_t Snapshot() const {
        return sequence.load(std::memory_order_acquire);
    }

    void Changed(Range range) {
        std::scoped_lock lock{mutex};
        const auto next = sequence.load(std::memory_order_relaxed) + 1;
        if (range.count == 0 || range.count >= epochs.size()) {
            global = next;
        } else {
            for (std::uint32_t i = 0; i < range.count; ++i) {
                epochs[(range.first + i) % epochs.size()] = next;
            }
        }
        sequence.store(next, std::memory_order_release);
    }

    [[nodiscard]] bool Unchanged(std::uint64_t snapshot, std::span<const Range> ranges) const {
        std::scoped_lock lock{mutex};
        if (global > snapshot || ranges.empty()) {
            return false;
        }
        for (const auto range : ranges) {
            if (range.count == 0 || range.count > MaxCheckedPages) {
                return false;
            }
            for (std::uint32_t i = 0; i < range.count; ++i) {
                if (epochs[(range.first + i) % epochs.size()] > snapshot) {
                    return false;
                }
            }
        }
        return true;
    }

private:
    // Pages that share a bucket can conservatively invalidate each other.
    std::array<std::uint64_t, 8192> epochs{};
    mutable std::mutex mutex;
    std::atomic<std::uint64_t> sequence{};
    std::uint64_t global{};
};

} // namespace VideoCore
