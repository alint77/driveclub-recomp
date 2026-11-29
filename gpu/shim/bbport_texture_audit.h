// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "bbport_diagnostics.h"

#if BB_DIAGNOSTICS
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <span>
#include <unordered_map>

namespace BbTextureAudit {

using Address = std::uint64_t;
struct Range {
    Address first;
    Address last;

    bool Overlaps(Range other, unsigned page_bits) const {
        return (first >> page_bits) <= (other.last >> page_bits) &&
               (other.first >> page_bits) <= (last >> page_bits);
    }
};

inline bool Enabled() {
    static const char* enabled = BB_DIAGNOSTIC_ENV("BB_TEXTURE_MEMO_AUDIT");
    return enabled && enabled[0] == '1';
}

struct Entry {
    std::array<Range, 32> ranges{};
    std::uint64_t stamp = 0;
    std::size_t count = 0;
    bool complete = true;

    void Add(Address addr, Address size) {
        if (!size || addr > std::numeric_limits<Address>::max() - (size - 1) ||
            count == ranges.size()) {
            complete = false;
            return;
        }
        ranges[count++] = {addr, addr + size - 1};
    }
};

inline std::mutex mutation_lock;
inline std::uint64_t sequence = 0;
inline std::uint64_t unknown = 0;
inline std::array<Range, 4096> mutations;
inline thread_local std::unordered_map<const void*, Entry> entries;
inline thread_local std::uint64_t generation_misses, known, exact, page_64k, page_1m;

inline void Changed(Address addr, Address size) {
    if (!Enabled()) {
        return;
    }
    std::scoped_lock lock{mutation_lock};
    ++sequence;
    if (!size || addr > std::numeric_limits<Address>::max() - (size - 1)) {
        unknown = sequence;
        return;
    }
    mutations[sequence % mutations.size()] = {addr, addr + size - 1};
}

inline std::uint64_t Snapshot() {
    std::scoped_lock lock{mutation_lock};
    return sequence;
}

inline void Save(const void* slot, const Entry& entry) {
    entries.insert_or_assign(slot, entry);
}

inline void Check(const void* slot) {
    ++generation_misses;
    const auto it = entries.find(slot);
    if (it == entries.end() || !it->second.complete || !it->second.count) {
        return;
    }

    const auto& entry = it->second;
    std::scoped_lock lock{mutation_lock};
    if (sequence - entry.stamp > mutations.size() || unknown > entry.stamp) {
        return;
    }
    ++known;
    bool exact_hit = true;
    bool page_64k_hit = true;
    bool page_1m_hit = true;
    for (auto serial = entry.stamp + 1; serial <= sequence && exact_hit; ++serial) {
        const auto changed = mutations[serial % mutations.size()];
        for (const auto range : std::span(entry.ranges).first(entry.count)) {
            exact_hit &= !range.Overlaps(changed, 0);
            page_64k_hit &= !range.Overlaps(changed, 16);
            page_1m_hit &= !range.Overlaps(changed, 20);
        }
    }
    exact += exact_hit;
    page_64k += page_64k_hit;
    page_1m += page_1m_hit;
}

inline void Report() {
    if (!Enabled() || !generation_misses) {
        return;
    }
    std::printf("Texture range audit: %llu generation misses, %llu tracked, "
                "%llu unchanged exact, %llu unchanged 64KiB, %llu unchanged 1MiB\n",
                static_cast<unsigned long long>(generation_misses),
                static_cast<unsigned long long>(known), static_cast<unsigned long long>(exact),
                static_cast<unsigned long long>(page_64k),
                static_cast<unsigned long long>(page_1m));
    generation_misses = known = exact = page_64k = page_1m = 0;
}

} // namespace BbTextureAudit
#endif

