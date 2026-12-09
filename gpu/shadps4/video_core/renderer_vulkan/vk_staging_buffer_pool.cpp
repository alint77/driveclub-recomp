// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "bbport_toggles.h"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/types.h"
#include "core/devtools/widget/gpu_memory.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"

namespace Vulkan {

using VideoCore::MemoryType;

namespace {

// bbport: staging memory is populated (allocated and cleared) by the kernel on first CPU access,
// ~2 ms per 16 MiB block. Streaming bursts a few seconds apart re-created the blocks trimmed
// in between and copies into them ran at 0.3 GB/s (stutter). Blocks now live 30 s idle, the
// upload ring keeps BB_STAGING_KEEP_MB (512) and is populated at startup.
constexpr u64 RING_IDLE_FRAMES = 3000;
constexpr u64 LARGE_IDLE_FRAMES = 3000;
// bbport: DeviceLocal staging buffers sit in GPU VRAM (no Windows CPU zero-fault cost).
// Trim them promptly once a track-load detile burst finishes instead of pinning ~900 MiB for 50s+.
constexpr u64 DEVICE_RING_IDLE_FRAMES = 120;
constexpr u64 DEVICE_LARGE_IDLE_FRAMES = 120;
constexpr u64 PREWARM_BLOCKS = 8;
constexpr u64 LARGE_MIN_GRANULARITY = 64_KB;
constexpr u64 BLOCK_SIZE = 16_MB;

u64 RoundAllocationSize(u64 size) {
    const u64 step = std::max(std::bit_floor(size) / 4, LARGE_MIN_GRANULARITY);
    return Common::AlignUp(size, step);
}

} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const char* env = std::getenv("BB_STAGING_KEEP_MB");
    keep_blocks = (env ? std::strtoull(env, nullptr, 10) : 512) * 1_MB / BLOCK_SIZE;
    const char* vram_opt_env = std::getenv("BB_STAGING_VRAM_OPT");
    vram_trim_opt = !(vram_opt_env && vram_opt_env[0] == '0');
    const char* dev_keep_env = std::getenv("BB_STAGING_VRAM_KEEP_MB");
    device_keep_blocks = (dev_keep_env ? std::strtoull(dev_keep_env, nullptr, 10) : 32) * 1_MB / BLOCK_SIZE;
    Ring& ring = rings[u32(MemoryType::HostUncached)];
    for (u64 i = 0; i < PREWARM_BLOCKS; ++i) {
        auto& block = ring.blocks.emplace_back(Block{
            .buffer = std::make_unique<VideoCore::StreamBuffer>(
                instance, scheduler, MemoryType::HostUncached, BLOCK_SIZE),
            .last_used_frame = frame,
        });
        if (!block.buffer->mapped_data.empty()) {
            std::memset(block.buffer->mapped_data.data(), 0, block.buffer->mapped_data.size());
        }
    }
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(u64 size, MemoryType type, u64 alignment,
                                            bool deferred) {
    Ring& ring = rings[u32(type)];
    if (deferred || size > BLOCK_SIZE) {
        return RequestLarge(size, type, deferred);
    }
    return RequestFromRing(ring, size, alignment, type);
}

StagingBufferRef StagingBufferPool::RequestFromRing(Ring& ring, u64 size, u64 alignment,
                                                    MemoryType type) {
    Block* best{};
    u64 best_offset{};
    for (size_t i = 0; i < ring.blocks.size(); ++i) {
        const size_t index = (ring.current + i) % ring.blocks.size();
        Block* block = &ring.blocks[index];
        if (const auto offset = block->buffer->Reserve(size, alignment, false)) {
            ring.current = index;
            best = block;
            best_offset = *offset;
            break;
        }
    }

    if (!best) {
        best = &ring.blocks.emplace_back(Block{
            .buffer =
                std::make_unique<VideoCore::StreamBuffer>(instance, scheduler, type, BLOCK_SIZE),
            .last_used_frame = frame,
        });
        ring.current = ring.blocks.size() - 1;
        best_offset = *best->buffer->Reserve(size, alignment, false);
    }

    auto& buffer = *best->buffer;
    best->last_used_frame = frame;

    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = best_offset,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data() + best_offset;
    }
    return ref;
}

StagingBufferRef StagingBufferPool::RequestLarge(u64 size, MemoryType type, bool deferred) {
    std::scoped_lock lk{large_mutex};
    auto& cache = large_caches[u32(type)];
    // Held requests (readbacks) come in arbitrary sizes: a power-of-two bucket lets the buffers be
    // reused, where a 25% window mostly allocated (and later freed) a device buffer per request.
    const u64 alloc_size = deferred ? std::bit_ceil(std::max<u64>(size, 256 * 1024)) : size;
    const u64 max_size = deferred ? alloc_size * 2 - 1
                                  : std::max(size + size / 4, RoundAllocationSize(size));

    LargeBuffer* best{};
    for (LargeBuffer& entry : cache) {
        const u64 entry_size = entry.buffer->SizeBytes();
        if (entry.held || entry_size < alloc_size || entry_size > max_size ||
            !scheduler.IsFree(entry.tick)) {
            continue;
        }
        if (!best || entry_size < best->buffer->SizeBytes()) {
            best = &entry;
        }
    }

    if (!best) {
        best = &cache.emplace_back(LargeBuffer{
            .buffer = std::make_unique<VideoCore::Buffer>(
                instance, 0, deferred ? alloc_size : RoundAllocationSize(size), type,
                "StagingBufferPool:Dedicated"),
            .tick = 0,
            .last_used_frame = frame,
            .held = false,
        });
    }

    best->tick = scheduler.CurrentTick();
    best->last_used_frame = frame;
    best->held = deferred;

    VideoCore::Buffer& buffer = *best->buffer;
    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = 0,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data();
    }
    return ref;
}

void StagingBufferPool::FreeDeferred(const StagingBufferRef& ref) {
    std::scoped_lock lk{large_mutex};
    auto& cache = large_caches[u32(ref.type)];
    const auto it = std::ranges::find_if(
        cache, [&](const LargeBuffer& entry) { return entry.buffer.get() == ref.buffer; });
    ASSERT_MSG(it != cache.end() && it->held, "FreeDeferred on an allocation that is not held");
    it->held = false;
    it->tick = scheduler.CurrentTick();
    it->last_used_frame = frame;
}

void StagingBufferPool::TickFrame() {
    ++frame;
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        TrimRing(rings[i], static_cast<MemoryType>(i));
    }
    {
        std::scoped_lock lk{large_mutex};
        for (size_t i = 0; i < NUM_TYPES; ++i) {
            TrimLarge(large_caches[i], static_cast<MemoryType>(i));
        }
    }
    PublishStats();
}

void StagingBufferPool::TrimRing(Ring& ring, MemoryType type) {
    const bool is_device = vram_trim_opt && type == MemoryType::DeviceLocal;
    const u64 min_keep = is_device ? device_keep_blocks : keep_blocks;
    const u64 idle_limit = is_device ? DEVICE_RING_IDLE_FRAMES : RING_IDLE_FRAMES;
    auto& blocks = ring.blocks;
    for (size_t i = blocks.size(); i-- > 0;) {
        const Block& block = blocks[i];
        if (blocks.size() <= min_keep || frame - block.last_used_frame < idle_limit ||
            !scheduler.IsFree(block.buffer->LastTick())) {
            continue;
        }
        blocks.erase(blocks.begin() + i);
        if (i < ring.current) {
            --ring.current;
        } else if (i == ring.current) {
            ring.current = 0;
        }
        // bbport: pace VRAM frees to 1 block/frame to avoid a WDDM decommit hitch when
        // a 20+ block loading burst expires all at once.
        if (is_device) {
            break;
        }
    }
    if (ring.current >= blocks.size()) {
        ring.current = 0;
    }
}

void StagingBufferPool::TrimLarge(std::vector<LargeBuffer>& cache, MemoryType type) {
    const bool is_device = vram_trim_opt && type == MemoryType::DeviceLocal;
    const u64 idle_limit = is_device ? DEVICE_LARGE_IDLE_FRAMES : LARGE_IDLE_FRAMES;
    if (is_device) {
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if (!it->held && frame - it->last_used_frame >= idle_limit && scheduler.IsFree(it->tick)) {
                cache.erase(it);
                break; // 1 large VRAM buffer/frame to avoid WDDM decommit spikes
            }
        }
        return;
    }
    std::erase_if(cache, [this, idle_limit](const LargeBuffer& entry) {
        return !entry.held && frame - entry.last_used_frame >= idle_limit &&
               scheduler.IsFree(entry.tick);
    });
}

void StagingBufferPool::PublishStats() const {
    using namespace Core::Devtools::Widget;
    if (!GpuMemoryViewer::IsEnabled()) {
        return;
    }
    static constexpr std::array<const char*, NUM_TYPES> names = {"DeviceLocal", "HostUncached",
                                                                 "HostCached"};
    GpuMemoryGroup group{.name = "Staging"};
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        u64 bytes = 0;
        for (const Block& block : rings[i].blocks) {
            bytes += block.buffer->SizeBytes();
        }
        {
            std::scoped_lock lk{large_mutex};
            for (const LargeBuffer& entry : large_caches[i]) {
                bytes += entry.buffer->SizeBytes();
            }
        }
        if (bytes != 0) {
            group.rows.push_back({.name = names[i], .bytes = bytes});
        }
    }
    GpuMemoryViewer::Publish(std::move(group));
}

#if BB_NVTX
void StagingBufferPool::DumpVramSummary() const {
    static constexpr std::array<const char*, NUM_TYPES> names = {"DeviceLocal", "HostUncached", "HostCached"};
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        u64 ring_bytes = 0, large_bytes = 0;
        size_t large_cnt = 0;
        for (const Block& block : rings[i].blocks) {
            ring_bytes += block.buffer->SizeBytes();
        }
        {
            std::scoped_lock lk{large_mutex};
            large_cnt = large_caches[i].size();
            for (const LargeBuffer& entry : large_caches[i]) {
                large_bytes += entry.buffer->SizeBytes();
            }
        }
        if (ring_bytes || large_bytes) {
            std::printf("VRAM_REPORT StagingPool[%s]: ring=%zu blocks (%.1f MiB), large=%zu bufs (%.1f MiB), total=%.1f MiB\n",
                        names[i], rings[i].blocks.size(), ring_bytes / 1048576.0,
                        large_cnt, large_bytes / 1048576.0, (ring_bytes + large_bytes) / 1048576.0);
        }
    }
}
#endif

} // namespace Vulkan
