// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include "common/bytes_equal.h"
#include <chrono>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>
#include <mutex>
#include <thread>
#include <queue>

#include "bbport_phase.h"
#include "bbport_toggles.h"
#include "video_core/renderer_vulkan/vk_reflex.h"
#include "video_core/renderer_vulkan/vk_graphics_push_memo.h"
#include "common/assert.h"
#include "common/interval_set.h"
#include "common/unique_function.h"
#include "video_core/amdgpu/regs_color.h"
#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"

namespace tracy {
class VkCtxScope;
}

namespace Vulkan {

class Instance;

struct RenderAttachment {
    vk::ImageView image_view;
    vk::ImageLayout image_layout;
    std::array<u32, 4> clear_value;
    union {
        u32 is_clear;
        struct {
            bool has_depth;
            bool depth_clear;
            bool has_stencil;
            bool stencil_clear;
        };
    };
};
static_assert(std::has_unique_object_representations_v<RenderAttachment>);

struct RenderState {
    std::array<RenderAttachment, 8> color_attachments;
    RenderAttachment depth_stencil_attachment;
    u16 width;
    u16 height;
    u16 num_layers;
    u16 num_color_attachments;

    bool operator==(const RenderState& other) const noexcept {
        return Common::BytesEqual<sizeof(RenderState)>(this, &other);
    }
};
static_assert(std::has_unique_object_representations_v<RenderState>);

struct SubmitInfo {
    std::array<vk::Semaphore, 4> wait_semas;
    std::array<u64, 4> wait_ticks;
    std::array<vk::Semaphore, 4> signal_semas;
    std::array<u64, 4> signal_ticks;
    vk::Fence fence;
    u32 num_wait_semas;
    u32 num_signal_semas;

    void AddWait(vk::Semaphore semaphore, u64 tick = 1) {
        wait_semas[num_wait_semas] = semaphore;
        wait_ticks[num_wait_semas++] = tick;
    }

    void AddSignal(vk::Semaphore semaphore, u64 tick = 1) {
        signal_semas[num_signal_semas] = semaphore;
        signal_ticks[num_signal_semas++] = tick;
    }

    void AddSignal(vk::Fence fence) {
        this->fence = fence;
    }
};

using Viewports = boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS>;
using Scissors = boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS>;
using ColorWriteMasks = std::array<vk::ColorComponentFlags, AmdGpu::NUM_COLOR_BUFFERS>;
struct StencilOps {
    vk::StencilOp fail_op{};
    vk::StencilOp pass_op{};
    vk::StencilOp depth_fail_op{};
    vk::CompareOp compare_op{};

    bool operator==(const StencilOps& other) const {
        return fail_op == other.fail_op && pass_op == other.pass_op &&
               depth_fail_op == other.depth_fail_op && compare_op == other.compare_op;
    }
};
struct DynamicState {
    struct {
        bool viewports : 1;
        bool scissors : 1;

        bool depth_test_enabled : 1;
        bool depth_write_enabled : 1;
        bool depth_compare_op : 1;

        bool depth_bounds_test_enabled : 1;
        bool depth_bounds : 1;

        bool depth_bias_enabled : 1;
        bool depth_bias : 1;

        bool stencil_test_enabled : 1;
        bool stencil_front_ops : 1;
        bool stencil_front_reference : 1;
        bool stencil_front_write_mask : 1;
        bool stencil_front_compare_mask : 1;
        bool stencil_back_ops : 1;
        bool stencil_back_reference : 1;
        bool stencil_back_write_mask : 1;
        bool stencil_back_compare_mask : 1;

        bool primitive_restart_enable : 1;
        bool rasterizer_discard_enable : 1;
        bool cull_mode : 1;
        bool front_face : 1;

        bool blend_constants : 1;
        bool color_write_masks : 1;
        bool line_width : 1;
        bool feedback_loop_enabled : 1;
    } dirty_state{};

    Viewports viewports{};
    Scissors scissors{};

    bool depth_test_enabled{};
    bool depth_write_enabled{};
    vk::CompareOp depth_compare_op{};

    bool depth_bounds_test_enabled{};
    float depth_bounds_min{};
    float depth_bounds_max{};

    bool depth_bias_enabled{};
    float depth_bias_constant{};
    float depth_bias_clamp{};
    float depth_bias_slope{};

    bool stencil_test_enabled{};
    StencilOps stencil_front_ops{};
    u32 stencil_front_reference{};
    u32 stencil_front_write_mask{};
    u32 stencil_front_compare_mask{};
    StencilOps stencil_back_ops{};
    u32 stencil_back_reference{};
    u32 stencil_back_write_mask{};
    u32 stencil_back_compare_mask{};

    bool primitive_restart_enable{};
    bool rasterizer_discard_enable{};
    vk::CullModeFlags cull_mode{};
    vk::FrontFace front_face{};

    std::array<float, 4> blend_constants{};
    ColorWriteMasks color_write_masks{};
    float line_width{};
    bool feedback_loop_enabled{};

    bool sample_locs_dirty{true};
    u32 sample_locs_samples{};
    u32 sample_locs_word0{};
    u32 sample_locs_word1{};

    /// Commits the dynamic state to the provided command buffer (a null one only clears the
    /// flags that committing clears).
    void Commit(const Instance& instance, const vk::CommandBuffer& cmdbuf);

    /// bbport: passes each dirty state change to `emit` as a small command closure holding only
    /// its own values (recording a copy of the whole state per draw was a hot spot), and clears
    /// the flags it emitted. Flags whose test is disabled stay dirty, as in Commit.
    template <typename Emit>
    void CommitWith(bool depth_bounds_supported, bool color_write_mask_supported,
                    bool feedback_loop_supported, Emit&& emit) {
        using Face = vk::StencilFaceFlagBits;
        if (dirty_state.viewports) {
            dirty_state.viewports = false;
            emit([v = viewports](vk::CommandBuffer c) { c.setViewportWithCount(v); });
        }
        if (dirty_state.scissors) {
            dirty_state.scissors = false;
            emit([v = scissors](vk::CommandBuffer c) { c.setScissorWithCount(v); });
        }
        if (dirty_state.depth_test_enabled) {
            dirty_state.depth_test_enabled = false;
            emit([v = depth_test_enabled](vk::CommandBuffer c) { c.setDepthTestEnable(v); });
        }
        if (dirty_state.depth_write_enabled) {
            // Must be set in a command buffer even if depth test is disabled.
            dirty_state.depth_write_enabled = false;
            emit([v = depth_write_enabled](vk::CommandBuffer c) { c.setDepthWriteEnable(v); });
        }
        if (depth_test_enabled && dirty_state.depth_compare_op) {
            dirty_state.depth_compare_op = false;
            emit([v = depth_compare_op](vk::CommandBuffer c) { c.setDepthCompareOp(v); });
        }
        if (dirty_state.depth_bounds_test_enabled) {
            dirty_state.depth_bounds_test_enabled = false;
            if (depth_bounds_supported) {
                emit([v = depth_bounds_test_enabled](vk::CommandBuffer c) {
                    c.setDepthBoundsTestEnable(v);
                });
            }
        }
        if (depth_bounds_test_enabled && dirty_state.depth_bounds) {
            dirty_state.depth_bounds = false;
            if (depth_bounds_supported) {
                emit([lo = depth_bounds_min, hi = depth_bounds_max](vk::CommandBuffer c) {
                    c.setDepthBounds(lo, hi);
                });
            }
        }
        if (dirty_state.depth_bias_enabled) {
            dirty_state.depth_bias_enabled = false;
            emit([v = depth_bias_enabled](vk::CommandBuffer c) { c.setDepthBiasEnable(v); });
        }
        if (depth_bias_enabled && dirty_state.depth_bias) {
            dirty_state.depth_bias = false;
            emit([k = depth_bias_constant, clamp = depth_bias_clamp,
                  slope = depth_bias_slope](vk::CommandBuffer c) { c.setDepthBias(k, clamp, slope); });
        }
        if (dirty_state.stencil_test_enabled) {
            dirty_state.stencil_test_enabled = false;
            emit([v = stencil_test_enabled](vk::CommandBuffer c) { c.setStencilTestEnable(v); });
        }
        if (stencil_test_enabled) {
            const auto ops = [&](Face face, const StencilOps& o) {
                emit([face, o](vk::CommandBuffer c) {
                    c.setStencilOp(face, o.fail_op, o.pass_op, o.depth_fail_op, o.compare_op);
                });
            };
            if (dirty_state.stencil_front_ops && dirty_state.stencil_back_ops &&
                stencil_front_ops == stencil_back_ops) {
                ops(Face::eFrontAndBack, stencil_front_ops);
            } else {
                if (dirty_state.stencil_front_ops) {
                    ops(Face::eFront, stencil_front_ops);
                }
                if (dirty_state.stencil_back_ops) {
                    ops(Face::eBack, stencil_back_ops);
                }
            }
            dirty_state.stencil_front_ops = dirty_state.stencil_back_ops = false;

            const auto reference = [&](Face face, u32 v) {
                emit([face, v](vk::CommandBuffer c) { c.setStencilReference(face, v); });
            };
            if (dirty_state.stencil_front_reference && dirty_state.stencil_back_reference &&
                stencil_front_reference == stencil_back_reference) {
                reference(Face::eFrontAndBack, stencil_front_reference);
            } else {
                if (dirty_state.stencil_front_reference) {
                    reference(Face::eFront, stencil_front_reference);
                }
                if (dirty_state.stencil_back_reference) {
                    reference(Face::eBack, stencil_back_reference);
                }
            }
            dirty_state.stencil_front_reference = dirty_state.stencil_back_reference = false;

            const auto write_mask = [&](Face face, u32 v) {
                emit([face, v](vk::CommandBuffer c) { c.setStencilWriteMask(face, v); });
            };
            if (dirty_state.stencil_front_write_mask && dirty_state.stencil_back_write_mask &&
                stencil_front_write_mask == stencil_back_write_mask) {
                write_mask(Face::eFrontAndBack, stencil_front_write_mask);
            } else {
                if (dirty_state.stencil_front_write_mask) {
                    write_mask(Face::eFront, stencil_front_write_mask);
                }
                if (dirty_state.stencil_back_write_mask) {
                    write_mask(Face::eBack, stencil_back_write_mask);
                }
            }
            dirty_state.stencil_front_write_mask = dirty_state.stencil_back_write_mask = false;

            const auto compare_mask = [&](Face face, u32 v) {
                emit([face, v](vk::CommandBuffer c) { c.setStencilCompareMask(face, v); });
            };
            if (dirty_state.stencil_front_compare_mask && dirty_state.stencil_back_compare_mask &&
                stencil_front_compare_mask == stencil_back_compare_mask) {
                compare_mask(Face::eFrontAndBack, stencil_front_compare_mask);
            } else {
                if (dirty_state.stencil_front_compare_mask) {
                    compare_mask(Face::eFront, stencil_front_compare_mask);
                }
                if (dirty_state.stencil_back_compare_mask) {
                    compare_mask(Face::eBack, stencil_back_compare_mask);
                }
            }
            dirty_state.stencil_front_compare_mask = dirty_state.stencil_back_compare_mask = false;
        }
        if (dirty_state.primitive_restart_enable) {
            dirty_state.primitive_restart_enable = false;
            emit([v = primitive_restart_enable](vk::CommandBuffer c) {
                c.setPrimitiveRestartEnable(v);
            });
        }
        if (dirty_state.rasterizer_discard_enable) {
            dirty_state.rasterizer_discard_enable = false;
            emit([v = rasterizer_discard_enable](vk::CommandBuffer c) {
                c.setRasterizerDiscardEnable(v);
            });
        }
        if (dirty_state.cull_mode) {
            dirty_state.cull_mode = false;
            emit([v = cull_mode](vk::CommandBuffer c) { c.setCullMode(v); });
        }
        if (dirty_state.front_face) {
            dirty_state.front_face = false;
            emit([v = front_face](vk::CommandBuffer c) { c.setFrontFace(v); });
        }
        if (dirty_state.blend_constants) {
            dirty_state.blend_constants = false;
            emit([v = blend_constants](vk::CommandBuffer c) { c.setBlendConstants(v.data()); });
        }
        if (dirty_state.color_write_masks) {
            dirty_state.color_write_masks = false;
            if (color_write_mask_supported) {
                emit([v = color_write_masks](vk::CommandBuffer c) { c.setColorWriteMaskEXT(0, v); });
            }
        }
        if (dirty_state.line_width) {
            dirty_state.line_width = false;
            emit([v = line_width](vk::CommandBuffer c) { c.setLineWidth(v); });
        }
        if (dirty_state.feedback_loop_enabled && feedback_loop_supported) {
            dirty_state.feedback_loop_enabled = false;
            emit([v = feedback_loop_enabled](vk::CommandBuffer c) {
                c.setAttachmentFeedbackLoopEnableEXT(v ? vk::ImageAspectFlagBits::eColor
                                                       : vk::ImageAspectFlagBits::eNone);
            });
        }
    }

    /// bbport: true when Commit() would record anything. Flags that Commit() defers (their
    /// test is disabled) do not count.
    [[nodiscard]] bool AnyDirty() const noexcept {
        auto pending = dirty_state;
        if (!depth_test_enabled) {
            pending.depth_compare_op = false;
        }
        if (!depth_bounds_test_enabled) {
            pending.depth_bounds = false;
        }
        if (!depth_bias_enabled) {
            pending.depth_bias = false;
        }
        if (!stencil_test_enabled) {
            pending.stencil_front_ops = pending.stencil_back_ops = false;
            pending.stencil_front_reference = pending.stencil_back_reference = false;
            pending.stencil_front_write_mask = pending.stencil_back_write_mask = false;
            pending.stencil_front_compare_mask = pending.stencil_back_compare_mask = false;
        }
        static constexpr decltype(dirty_state) clean{};
        return std::memcmp(&pending, &clean, sizeof(pending)) != 0;
    }

    /// Invalidates all dynamic state to be flushed into the next command buffer.
    void Invalidate() {
        // bbport: named flags only; padding bits set by a memset made AnyDirty() always true.
        dirty_state.viewports = true;
        dirty_state.scissors = true;
        dirty_state.depth_test_enabled = true;
        dirty_state.depth_write_enabled = true;
        dirty_state.depth_compare_op = true;
        dirty_state.depth_bounds_test_enabled = true;
        dirty_state.depth_bounds = true;
        dirty_state.depth_bias_enabled = true;
        dirty_state.depth_bias = true;
        dirty_state.stencil_test_enabled = true;
        dirty_state.stencil_front_ops = true;
        dirty_state.stencil_front_reference = true;
        dirty_state.stencil_front_write_mask = true;
        dirty_state.stencil_front_compare_mask = true;
        dirty_state.stencil_back_ops = true;
        dirty_state.stencil_back_reference = true;
        dirty_state.stencil_back_write_mask = true;
        dirty_state.stencil_back_compare_mask = true;
        dirty_state.primitive_restart_enable = true;
        dirty_state.rasterizer_discard_enable = true;
        dirty_state.cull_mode = true;
        dirty_state.front_face = true;
        dirty_state.blend_constants = true;
        dirty_state.color_write_masks = true;
        dirty_state.line_width = true;
        dirty_state.feedback_loop_enabled = true;
        sample_locs_dirty = true;
    }

    void SetViewports(const Viewports& viewports_) {
        const size_t n = viewports_.size();
        bool same = (viewports.size() == n);
        if (same) {
            const auto* a = viewports.data();
            const auto* b = viewports_.data();
            for (size_t i = 0; i < n; ++i) {
                if (!(a[i] == b[i])) {
                    same = false;
                    break;
                }
            }
        }
        if (!same) {
            viewports = viewports_;
            dirty_state.viewports = true;
        }
    }

    void SetScissors(const Scissors& scissors_) {
        const size_t n = scissors_.size();
        if (scissors.size() != n ||
            (n != 0 && std::memcmp(scissors.data(), scissors_.data(), n * sizeof(vk::Rect2D)) != 0)) {
            scissors = scissors_;
            dirty_state.scissors = true;
        }
    }

    void SetDepthTestEnabled(const bool enabled) {
        if (depth_test_enabled != enabled) {
            depth_test_enabled = enabled;
            dirty_state.depth_test_enabled = true;
        }
    }

    void SetDepthWriteEnabled(const bool enabled) {
        if (depth_write_enabled != enabled) {
            depth_write_enabled = enabled;
            dirty_state.depth_write_enabled = true;
        }
    }

    void SetDepthCompareOp(const vk::CompareOp compare_op) {
        if (depth_compare_op != compare_op) {
            depth_compare_op = compare_op;
            dirty_state.depth_compare_op = true;
        }
    }

    void SetDepthBoundsTestEnabled(const bool enabled) {
        if (depth_bounds_test_enabled != enabled) {
            depth_bounds_test_enabled = enabled;
            dirty_state.depth_bounds_test_enabled = true;
        }
    }

    void SetDepthBounds(const float min, const float max) {
        if (depth_bounds_min != min || depth_bounds_max != max) {
            depth_bounds_min = min;
            depth_bounds_max = max;
            dirty_state.depth_bounds = true;
        }
    }

    void SetDepthBiasEnabled(const bool enabled) {
        if (depth_bias_enabled != enabled) {
            depth_bias_enabled = enabled;
            dirty_state.depth_bias_enabled = true;
        }
    }

    void SetDepthBias(const float constant, const float clamp, const float slope) {
        if (depth_bias_constant != constant || depth_bias_clamp != clamp ||
            depth_bias_slope != slope) {
            depth_bias_constant = constant;
            depth_bias_clamp = clamp;
            depth_bias_slope = slope;
            dirty_state.depth_bias = true;
        }
    }

    void SetStencilTestEnabled(const bool enabled) {
        if (stencil_test_enabled != enabled) {
            stencil_test_enabled = enabled;
            dirty_state.stencil_test_enabled = true;
        }
    }

    void SetStencilOps(const StencilOps& front_ops, const StencilOps& back_ops) {
        if (stencil_front_ops != front_ops) {
            stencil_front_ops = front_ops;
            dirty_state.stencil_front_ops = true;
        }
        if (stencil_back_ops != back_ops) {
            stencil_back_ops = back_ops;
            dirty_state.stencil_back_ops = true;
        }
    }

    void SetStencilReferences(const u32 front_reference, const u32 back_reference) {
        if (stencil_front_reference != front_reference) {
            stencil_front_reference = front_reference;
            dirty_state.stencil_front_reference = true;
        }
        if (stencil_back_reference != back_reference) {
            stencil_back_reference = back_reference;
            dirty_state.stencil_back_reference = true;
        }
    }

    void SetStencilWriteMasks(const u32 front_write_mask, const u32 back_write_mask) {
        if (stencil_front_write_mask != front_write_mask) {
            stencil_front_write_mask = front_write_mask;
            dirty_state.stencil_front_write_mask = true;
        }
        if (stencil_back_write_mask != back_write_mask) {
            stencil_back_write_mask = back_write_mask;
            dirty_state.stencil_back_write_mask = true;
        }
    }

    void SetStencilCompareMasks(const u32 front_compare_mask, const u32 back_compare_mask) {
        if (stencil_front_compare_mask != front_compare_mask) {
            stencil_front_compare_mask = front_compare_mask;
            dirty_state.stencil_front_compare_mask = true;
        }
        if (stencil_back_compare_mask != back_compare_mask) {
            stencil_back_compare_mask = back_compare_mask;
            dirty_state.stencil_back_compare_mask = true;
        }
    }

    void SetPrimitiveRestartEnabled(const bool enabled) {
        if (primitive_restart_enable != enabled) {
            primitive_restart_enable = enabled;
            dirty_state.primitive_restart_enable = true;
        }
    }

    void SetCullMode(const vk::CullModeFlags cull_mode_) {
        if (cull_mode != cull_mode_) {
            cull_mode = cull_mode_;
            dirty_state.cull_mode = true;
        }
    }

    void SetFrontFace(const vk::FrontFace front_face_) {
        if (front_face != front_face_) {
            front_face = front_face_;
            dirty_state.front_face = true;
        }
    }

    void SetBlendConstants(const std::array<float, 4> blend_constants_) {
        if (blend_constants != blend_constants_) {
            blend_constants = blend_constants_;
            dirty_state.blend_constants = true;
        }
    }

    void SetRasterizerDiscardEnabled(const bool enabled) {
        if (rasterizer_discard_enable != enabled) {
            rasterizer_discard_enable = enabled;
            dirty_state.rasterizer_discard_enable = true;
        }
    }

    void SetColorWriteMasks(const ColorWriteMasks& color_write_masks_) {
        if (!std::ranges::equal(color_write_masks, color_write_masks_)) {
            color_write_masks = color_write_masks_;
            dirty_state.color_write_masks = true;
        }
    }

    void SetLineWidth(const float width) {
        if (line_width != width) {
            line_width = width;
            dirty_state.line_width = true;
        }
    }

    void SetAttachmentFeedbackLoopEnabled(const bool enabled) {
        if (feedback_loop_enabled != enabled) {
            feedback_loop_enabled = enabled;
            dirty_state.feedback_loop_enabled = true;
        }
    }
};

using SubmitFunc = Common::UniqueFunction<void, SubmitInfo&>;

/// bbport: a block of deferred Vulkan commands. Commands are closures placed in
/// fixed storage (no allocation per command) and run in order on the recording thread.
class RecordChunk {
public:
    static constexpr size_t Capacity = 128 * 1024;

    /// Returns false (and leaves `func` untouched) when the chunk has no room.
    template <typename Func>
    bool Push(Func&& func) {
        using Command = TypedCommand<std::decay_t<Func>>;
        static_assert(sizeof(Command) <= Capacity, "recorded command is too large");
        const size_t offset = (used + alignof(Command) - 1) & ~(alignof(Command) - 1);
        if (offset + sizeof(Command) > Capacity) {
            return false;
        }
        auto* command = new (storage + offset) Command(std::forward<Func>(func));
        if (last) {
            last->next = command;
        } else {
            first = command;
        }
        last = command;
        used = offset + sizeof(Command);
        PrefetchAhead();
        return true;
    }

    /// Raw storage in the chunk for a command's variable-length data; null when full.
    void* Allocate(size_t bytes, size_t align) {
        const size_t offset = (used + align - 1) & ~(align - 1);
        if (offset + bytes > Capacity) {
            return nullptr;
        }
        used = offset + bytes;
        PrefetchAhead();
        return storage + offset;
    }

    /// ssport: storage for command data too large for any chunk. Owned by the chunk, so it
    /// lives until the chunk's commands have run (Execute) and is then freed.
    void* AllocateOverflow(size_t bytes) {
        overflow.push_back(std::make_unique<std::byte[]>(bytes));
        return overflow.back().get();
    }

    /// `cmdbuf` is read again for each command: a command may switch the buffer the ones after it
    /// record into (a queued submission begins the next buffer, Scheduler::FlushAsync).
    void Execute(const vk::CommandBuffer& cmdbuf) {
#if BB_NVTX
        if (BbPhase::counting) {
            // BB_B_PHASES (profiling builds): each command's time, by type ("R cmds").
            for (CommandBase* command = first; command;) {
                CommandBase* const next = command->next;
                const void* const fn = reinterpret_cast<const void*>(command->execute_and_destroy);
                const std::uint64_t t0 = __rdtsc();
                command->execute_and_destroy(command, cmdbuf);
                BbPhase::NoteCmd(fn, __rdtsc() - t0);
                command = next;
            }
            first = last = nullptr;
            used = 0;
            overflow.clear();
            return;
        }
#endif
        for (CommandBase* command = first; command;) {
            CommandBase* const next = command->next;
            command->execute_and_destroy(command, cmdbuf);
            command = next;
        }
        first = last = nullptr;
        used = 0;
        overflow.clear();
    }

    [[nodiscard]] bool Empty() const noexcept {
        return first == nullptr;
    }

    [[nodiscard]] size_t Size() const noexcept {
        return used;
    }

private:
    /// The recording thread last read these cache lines: the first write to each has to take
    /// it back from that core. Requesting ownership a few lines ahead overlaps those
    /// transfers instead of stalling on each (RecordPrefetch).
    void PrefetchAhead() const {
        if (!BbToggle::Disabled(BbToggle::RecordPrefetch)) {
            __builtin_prefetch(storage + used + 384, 1, 3);
            __builtin_prefetch(storage + used + 448, 1, 3);
        }
    }

    struct CommandBase {
        void (*execute_and_destroy)(CommandBase*, vk::CommandBuffer);
        CommandBase* next{};
    };
    template <typename Func>
    struct TypedCommand final : CommandBase {
        explicit TypedCommand(Func&& func_) : CommandBase{&Run}, func{std::move(func_)} {}
        explicit TypedCommand(const Func& func_) : CommandBase{&Run}, func{func_} {}

        static void Run(CommandBase* base, vk::CommandBuffer cmdbuf) {
            auto* command = static_cast<TypedCommand*>(base);
            command->func(cmdbuf);
            command->~TypedCommand();
        }

        Func func;
    };

    alignas(64) std::byte storage[Capacity];
    std::vector<std::unique_ptr<std::byte[]>> overflow;
    size_t used = 0;
    CommandBase* first{};
    CommandBase* last{};
};

class Scheduler {
public:
    /// `threaded_recording`: Vulkan commands passed to Record() are recorded by a worker thread.
    explicit Scheduler(const Instance& instance, bool threaded_recording = false);
    ~Scheduler();

    /// Sends the current execution context to the GPU
    /// and increments the scheduler timeline semaphore.
    void Flush(SubmitInfo& info);

    /// Sends the current execution context to the GPU
    /// and increments the scheduler timeline semaphore.
    void Flush();

    /// bbport: Flush() whose submission runs on the recording thread (BB_ASYNC_SUBMIT, default on, with
    /// threaded recording; otherwise Flush()). The caller does not wait for the recording thread
    /// to finish the buffer, nor for the driver's submit: it records the next commands at once.
    /// The tick is taken here as in Flush(), so CurrentTick(), Wait() and IsFree() keep their
    /// meaning; a Wait() for this tick returns once the recording thread has submitted it and the
    /// GPU has run it. Every synchronous Flush()/Finish() waits for the recording thread first,
    /// so the queue still receives this scheduler's submissions in tick order.
    void FlushAsync();

    /// See host_read_barrier.
    void RequestHostReadBarrier() {
        host_read_barrier.store(true, std::memory_order_relaxed);
    }

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(u32 site = 4);

    /// bbport: waits for the work submitted so far but leaves the command buffer being
    /// recorded open, so a CommandBuffer() the caller holds stays valid (Finish() submits it:
    /// recording into a submitted buffer crashes AMD's driver).
    void WaitSubmitted();

    /// Waits for the given tick to trigger on the GPU.
    void Wait(u64 tick, u32 site = 0);

    /// Attempts to execute operations whose tick the GPU has caught up with.
    void PopPendingOperations();

    /// Starts a new rendering scope with provided state.
    void BeginRendering(const RenderState& new_state, u64 known_pass_seq = 0);

    /// Ends current rendering scope.
    void EndRendering();

    /// bbport: Reflex frame attribution associated with this scheduler / recording batch.
    void SetFrameId(u64 frame_id) {
        recording_id.SetFrameId(frame_id);
    }
    [[nodiscard]] u64 GetFrameId() const noexcept {
        return recording_id.RecordingId();
    }

    /// bbport: adopt the guest simulation identity captured when a top-level graphics
    /// submission was accepted (see Liverpool::SubmitGfx). The accepted value applies
    /// immediately to the currently open buffer and persistently to every command buffer
    /// allocated for that submission, instead of the live counter that the guest may already
    /// have advanced past. A new source boundary is the only thing that replaces it.
    void SetSubmissionFrameId(u64 frame_id);

    /// bbport: Out-of-band queue marker configuration for compositor / presentation blits.
    void SetOutOfBand(bool oob) {
        is_out_of_band = oob;
    }
    // Latency attribution and queue routing are separate: CPU flip preparation
    // remains ordered with game draws even when its markers are out of band.
    void SetPresentQueue(bool use_present) {
        use_present_queue = use_present;
    }
    [[nodiscard]] bool IsOutOfBand() const noexcept {
        return is_out_of_band;
    }

    /// Sets a function to be called on every scheduler submission.
    void SetSubmitCallback(SubmitFunc&& on_submit) {
        this->on_submit = std::move(on_submit);
    }

    /// Returns the current render state.
    const RenderState& GetRenderState() const {
        return render_state;
    }

    /// Returns the current pipeline dynamic state tracking.
    DynamicState& GetDynamicState() {
        return dynamic_state;
    }

    /// Returns the current command buffer for recording on the calling thread. With threaded
    /// recording this first waits until all commands passed to Record() are recorded, then
    /// records directly (Record() included, so callers may mix both) until the next
    /// KickRecording() or submission.
    [[gnu::noinline]] vk::CommandBuffer CommandBuffer() {
        if (recording_threaded && !direct_mode) {
            SyncRecording();
            direct_mode = true;
            direct_recordings.fetch_add(1, std::memory_order_relaxed);
            TraceDirectRecording(__builtin_return_address(0));
        }
        // bbport: a caller that takes the raw command buffer may record into it. Conservative:
        // over-approximating only keeps the Reflex boundary flush, never drops recorded work.
        has_recorded_work = true;
        InvalidateGraphicsPushDescriptors();
        InvalidateGraphicsBinds(false);
        InvalidateComputePipeline(false);
        if (SkipRedundantBindsMode() == 2) [[unlikely]] {
            recorder_bind_shadow.ResetAll();
        }
        return current_cmdbuf;
    }

    static int SkipRedundantBindsMode() noexcept {
        static const int mode = [] {
            const char* env = std::getenv("BB_SKIP_REDUNDANT_BINDS");
            return env ? std::atoi(env) : 1;
        }();
        return mode;
    }

    void InvalidateGraphicsBinds(bool notify_recorder = true) {
        bound_graphics_pipeline = vk::Pipeline{};
        bound_vertex_input.valid = false;
        bound_vertex_buffers.valid = false;
        bound_index_buffer.valid = false;
        if (notify_recorder && SkipRedundantBindsMode() == 2) [[unlikely]] {
            Record([this](vk::CommandBuffer) { recorder_bind_shadow.ResetGraphics(); });
        }
    }

    void InvalidateComputePipeline(bool notify_recorder = true) {
        bound_compute_pipeline = vk::Pipeline{};
        if (notify_recorder && SkipRedundantBindsMode() == 2) [[unlikely]] {
            Record([this](vk::CommandBuffer) { recorder_bind_shadow.compute_pipeline = vk::Pipeline{}; });
        }
    }

    [[nodiscard]] bool NeedBindGraphicsPipeline(vk::Pipeline handle) noexcept {
        if (SkipRedundantBindsMode() == 0) {
            return true;
        }
        if (bound_graphics_pipeline == handle) {
            ++bind_skip_stats.gfx_pipe_skipped;
            return false;
        }
        bound_graphics_pipeline = handle;
        ++bind_skip_stats.gfx_pipe_emitted;
        return true;
    }

    [[nodiscard]] bool NeedBindComputePipeline(vk::Pipeline handle) noexcept {
        if (SkipRedundantBindsMode() == 0) {
            return true;
        }
        if (bound_compute_pipeline == handle) {
            ++bind_skip_stats.cs_pipe_skipped;
            return false;
        }
        bound_compute_pipeline = handle;
        ++bind_skip_stats.cs_pipe_emitted;
        return true;
    }

    [[nodiscard]] bool NeedBindIndexBuffer(vk::Buffer handle, u64 offset,
                                           vk::IndexType type) noexcept {
        if (SkipRedundantBindsMode() == 0) {
            return true;
        }
        if (bound_index_buffer.valid && bound_index_buffer.handle == handle &&
            bound_index_buffer.offset == offset && bound_index_buffer.type == type) {
            ++bind_skip_stats.ibo_skipped;
            return false;
        }
        bound_index_buffer = {handle, offset, type, true};
        ++bind_skip_stats.ibo_emitted;
        return true;
    }

    [[nodiscard]] bool NeedSetVertexInput(
        std::span<const vk::VertexInputBindingDescription2EXT> bindings,
        std::span<const vk::VertexInputAttributeDescription2EXT> attributes) noexcept {
        if (SkipRedundantBindsMode() == 0) {
            return true;
        }
        const u32 nb = static_cast<u32>(bindings.size());
        const u32 na = static_cast<u32>(attributes.size());
        if (bound_vertex_input.valid && bound_vertex_input.num_bindings == nb &&
            bound_vertex_input.num_attributes == na) {
            bool same = true;
            for (u32 i = 0; i < nb; ++i) {
                const auto& a = bindings[i];
                const auto& b = bound_vertex_input.bindings[i];
                if (a.binding != b.binding || a.stride != b.stride ||
                    a.inputRate != b.inputRate || a.divisor != b.divisor) {
                    same = false;
                    break;
                }
            }
            if (same) {
                for (u32 i = 0; i < na; ++i) {
                    const auto& a = attributes[i];
                    const auto& b = bound_vertex_input.attributes[i];
                    if (a.location != b.location || a.binding != b.binding ||
                        a.format != b.format || a.offset != b.offset) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) {
                ++bind_skip_stats.vinput_skipped;
                return false;
            }
        }
        if (nb <= bound_vertex_input.bindings.size() && na <= bound_vertex_input.attributes.size()) {
            for (u32 i = 0; i < nb; ++i) {
                const auto& a = bindings[i];
                bound_vertex_input.bindings[i] = {a.binding, a.stride, a.inputRate, a.divisor};
            }
            for (u32 i = 0; i < na; ++i) {
                const auto& a = attributes[i];
                bound_vertex_input.attributes[i] = {a.location, a.binding, a.format, a.offset};
            }
            bound_vertex_input.num_bindings = nb;
            bound_vertex_input.num_attributes = na;
            bound_vertex_input.valid = true;
        } else {
            bound_vertex_input.valid = false;
        }
        ++bind_skip_stats.vinput_emitted;
        return true;
    }

    [[nodiscard]] bool NeedBindVertexBuffers(const vk::Buffer* buffers,
                                             const vk::DeviceSize* offsets,
                                             const vk::DeviceSize* sizes,
                                             const vk::DeviceSize* strides, u32 count,
                                             bool has_sizes_strides) noexcept {
        if (SkipRedundantBindsMode() == 0) {
            return true;
        }
        if (bound_vertex_buffers.valid &&
            bound_vertex_buffers.has_sizes_strides == has_sizes_strides &&
            bound_vertex_buffers.count >= count) {
            bool same = true;
            for (u32 i = 0; i < count; ++i) {
                if (bound_vertex_buffers.buffers[i] != buffers[i] ||
                    bound_vertex_buffers.offsets[i] != offsets[i]) {
                    same = false;
                    break;
                }
            }
            if (same && has_sizes_strides) {
                for (u32 i = 0; i < count; ++i) {
                    if (bound_vertex_buffers.sizes[i] != sizes[i] ||
                        bound_vertex_buffers.strides[i] != strides[i]) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) {
                ++bind_skip_stats.vbo_skipped;
                return false;
            }
        }
        if (count <= bound_vertex_buffers.buffers.size()) {
            if (!bound_vertex_buffers.valid ||
                bound_vertex_buffers.has_sizes_strides != has_sizes_strides ||
                count > bound_vertex_buffers.count) {
                bound_vertex_buffers.count = count;
            }
            for (u32 i = 0; i < count; ++i) {
                bound_vertex_buffers.buffers[i] = buffers[i];
                bound_vertex_buffers.offsets[i] = offsets[i];
            }
            if (has_sizes_strides) {
                for (u32 i = 0; i < count; ++i) {
                    bound_vertex_buffers.sizes[i] = sizes[i];
                    bound_vertex_buffers.strides[i] = strides[i];
                }
            }
            bound_vertex_buffers.has_sizes_strides = has_sizes_strides;
            bound_vertex_buffers.valid = true;
        } else {
            bound_vertex_buffers.valid = false;
        }
        ++bind_skip_stats.vbo_emitted;
        return true;
    }

    struct BindSkipStats {
        u64 gfx_pipe_skipped = 0, gfx_pipe_emitted = 0;
        u64 cs_pipe_skipped = 0, cs_pipe_emitted = 0;
        u64 vinput_skipped = 0, vinput_emitted = 0;
        u64 vbo_skipped = 0, vbo_emitted = 0;
        u64 ibo_skipped = 0, ibo_emitted = 0;
        std::atomic<u64> verify_checks{0};
        std::atomic<u64> verify_mismatches{0};
    };

    struct BoundIndexState {
        vk::Buffer handle{};
        u64 offset = 0;
        vk::IndexType type{};
        bool valid = false;
    };
    struct CompactVertexBinding {
        u32 binding = 0;
        u32 stride = 0;
        vk::VertexInputRate inputRate{};
        u32 divisor = 0;
    };
    struct CompactVertexAttribute {
        u32 location = 0;
        u32 binding = 0;
        vk::Format format{};
        u32 offset = 0;
    };
    struct BoundVertexInputCompact {
        std::array<CompactVertexBinding, 32> bindings{};
        std::array<CompactVertexAttribute, 32> attributes{};
        u32 num_bindings = 0;
        u32 num_attributes = 0;
        bool valid = false;
    };
    struct BoundVertexInputState {
        std::array<vk::VertexInputBindingDescription2EXT, 32> bindings{};
        std::array<vk::VertexInputAttributeDescription2EXT, 32> attributes{};
        u32 num_bindings = 0;
        u32 num_attributes = 0;
        bool valid = false;
    };
    struct BoundVertexBuffersState {
        std::array<vk::Buffer, 32> buffers{};
        std::array<vk::DeviceSize, 32> offsets{};
        std::array<vk::DeviceSize, 32> sizes{};
        std::array<vk::DeviceSize, 32> strides{};
        u32 count = 0;
        bool has_sizes_strides = false;
        bool valid = false;
    };
    /// bbport: BB_SKIP_REDUNDANT_BINDS=2 recorder-thread shadow of the actual commands emitted.
    struct RecorderBindShadow {
        vk::Pipeline graphics_pipeline{};
        vk::Pipeline compute_pipeline{};
        BoundIndexState index_buffer{};
        BoundVertexInputState vertex_input{};
        BoundVertexBuffersState vertex_buffers{};
        void ResetGraphics() noexcept {
            graphics_pipeline = vk::Pipeline{};
            index_buffer.valid = false;
            vertex_input.valid = false;
            vertex_buffers.valid = false;
        }
        void ResetAll() noexcept {
            ResetGraphics();
            compute_pipeline = vk::Pipeline{};
        }
    };
    RecorderBindShadow& GetRecorderBindShadow() noexcept {
        return recorder_bind_shadow;
    }
    BindSkipStats& GetBindSkipStats() noexcept {
        return bind_skip_stats;
    }
    void MaybeLogBindSkipStats() noexcept;

    void InvalidateGraphicsPushDescriptors() noexcept {
        graphics_push_memo.Reset();
    }

    [[nodiscard]] GraphicsPushMemo::Comparison ObserveGraphicsPushDescriptors(
        vk::PipelineLayout layout, std::span<const vk::WriteDescriptorSet> writes) noexcept {
        return graphics_push_memo.Observe(layout, writes);
    }

    /// BB_RECORDER_TRACE=1: prints the most frequent CommandBuffer() callers every 2000 calls.
    static void TraceDirectRecording(void* caller);

    /// Records `func(vk::CommandBuffer)` in order with other commands. The closure must own
    /// everything it uses (capture by value): it may run later on the recording thread.
    /// InvalidateGraphicsPushDescriptors() before recording an untracked graphics descriptor update.
    template <typename Func>
    void Record(Func&& func) {
        BB_PIPE_CHECK_OBJ("Scheduler::Record", static_cast<const void*>(this));
        // bbport: any deferred or direct command counts as recorded work for the boundary flush.
        has_recorded_work = true;
        if (!recording_threaded || direct_mode) {
            func(current_cmdbuf);
            return;
        }
        if (BbToggle::Disabled(BbToggle::ThreadedRecording)) {
            SyncRecording();
            direct_mode = true;
            func(current_cmdbuf);
            return;
        }
        if (!CurrentChunk().Push(std::forward<Func>(func))) {
            RetireChunk();
            const bool pushed = CurrentChunk().Push(std::forward<Func>(func));
            ASSERT(pushed);
        }
    }

    /// True when Record() defers commands (and RecordData() copies into chunks).
    [[nodiscard]] bool IsRecordingDeferred() const noexcept {
        return recording_threaded && !direct_mode &&
               !BbToggle::Disabled(BbToggle::ThreadedRecording);
    }

    /// Makes room for `bytes` of RecordData() plus the command that uses them in the current
    /// chunk: data and command must share a chunk, which is recycled once executed.
    void ReserveRecordData(size_t bytes) {
        if (!IsRecordingDeferred() || bytes + 1024 > RecordChunk::Capacity) {
            return; // too large for a chunk: RecordData() puts it in the chunk's overflow storage
        }
        if (RecordChunk::Capacity - CurrentChunk().Size() < bytes + 1024) {
            RetireChunk();
        }
    }

    /// Copies `data` into recording storage that lives until the command that uses it has
    /// been recorded (the same chunk). With threaded recording off, returns `data` itself.
    template <typename T>
    std::span<const T> RecordData(std::span<const T> data) {
        if (!IsRecordingDeferred() || data.empty()) {
            return data;
        }
        // Room for the data and the command that follows it, so both stay in one chunk.
        const size_t bytes = data.size_bytes();
        if (bytes + alignof(T) + 1024 > RecordChunk::Capacity) {
            static_assert(alignof(T) <= alignof(std::max_align_t));
            auto* big = static_cast<T*>(CurrentChunk().AllocateOverflow(bytes));
            std::memcpy(big, data.data(), bytes);
            return {big, data.size()};
        }
        ReserveRecordData(bytes + alignof(T));
        auto* dst = static_cast<T*>(CurrentChunk().Allocate(bytes, alignof(T)));
        std::memcpy(dst, data.data(), bytes);
        return {dst, data.size()};
    }

    /// Allocates uninitialized storage in the current chunk after ReserveRecordData() ensured space.
    template <typename T>
    T* AllocateRecordArray(size_t count) {
        if (count == 0) {
            return nullptr;
        }
        return static_cast<T*>(CurrentChunk().Allocate(count * sizeof(T), alignof(T)));
    }

    /// Hands recorded commands to the recording thread. Called at points where no caller holds
    /// the raw command buffer (end of draws and dispatches); small batches are kept.
    void KickRecording(bool force = false);

    /// Waits until every recorded command is in the command buffer.
    void SyncRecording();

    /// bbport: guest memory copies on the recording thread (small ones, RecordHostCopy) or the
    /// copy threads (BbCopy::Async) must be done before the guest learns the GPU is past them
    /// (it may then rewrite the memory, e.g. UI vertices: flickering) and before the
    /// submission that reads them. Waits for all.
    /// `site`: the caller, for profiling (NVTX payload; see the definition).
    void WaitHostCopies(u32 site = 0);

    /// Runs `copy` on the recording thread in order with the commands (the thread spins for
    /// work anyway, so small copies cost no wakeup); WaitHostCopies() covers it.
    template <typename Func>
    void RecordHostCopy(Func&& copy) {
        Record([copy = std::forward<Func>(copy), this,
                seq = ++host_copies_issued](vk::CommandBuffer) {
            copy();
            host_copies_done.store(seq, std::memory_order_release);
        });
    }

    /// bbport: runs `signal` once the guest memory copies issued so far are done, without
    /// waiting here: the recording thread reaches it after the copies queued before it and hands
    /// it to the copy threads' completion (BbCopy::AfterCopies).
    void SignalAfterHostCopies(std::function<void()> signal);

    /// bbport: before a guest-visible write that is not deferred (WriteData, end-of-shader
    /// fences, flip): waits until every signal handed to SignalAfterHostCopies ran, so that
    /// the write cannot overtake an earlier fence. Otherwise the guest, seeing the later value,
    /// may free memory the earlier fence then writes into (corrupted heap, guest fault).
    void WaitDeferredSignals();

    /// Whether a render pass with exactly this state is open.
    [[nodiscard]] bool IsRenderingWith(const RenderState& state) const {
        return is_rendering && render_state == state;
    }

    /// bbport (BB_RT_FAST): non-zero sequence id of the currently open render pass, or 0 if none.
    [[nodiscard]] u64 ActivePassSeq() const noexcept {
        return active_pass_seq;
    }

    /// Whether BeginRendering(state) would start a new render pass.
    [[nodiscard]] bool WillBeginRendering(const RenderState& state) const {
        return !(is_rendering && render_state == state);
    }

    /// CommandBuffer() calls that waited for a recording thread (BB_FRAME_STATS).
    static inline std::atomic<u64> direct_recordings{0};

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return work_semaphore.CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) noexcept {
        if (work_semaphore.IsFree(tick)) {
            return true;
        }
        work_semaphore.Refresh();
        return work_semaphore.IsFree(tick);
    }

    /// Returns the scheduler timeline semaphore.
    [[nodiscard]] Semaphore* GetWorkSemaphore() noexcept {
        return &work_semaphore;
    }

    /// Defers an operation until the gpu has reached the current cpu tick.
    /// Will be run when submitting or calling PopPendingOperations.
    void DeferOperation(Common::UniqueFunction<void>&& func) {
        std::unique_lock lk(pending_ops_mutex);
        pending_ops.emplace(std::move(func), CurrentTick());
        num_pending_ops.fetch_add(1, std::memory_order_release);
    }

    /// Defers an operation until the gpu has reached the current cpu tick.
    /// Runs as soon as possible in another thread.
    void DeferPriorityOperation(Common::UniqueFunction<void>&& func) {
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops.emplace(std::move(func), CurrentTick());
        }
        priority_pending_ops_cv.notify_one();
    }

    static std::mutex submit_mutex;

private:
    void AllocateWorkerCommandBuffers();
    /// The recording thread's state for a new command buffer (identity, dynamic state, push memo).
    void BeginRecordingState();
    /// Takes a command buffer from the pool and begins it (current_cmdbuf).
    void BeginCommandBuffer();
    /// Ends `cmdbuf` and submits it with `info`, signalling `signal_value` on the timeline.
    void QueueSubmission(vk::CommandBuffer cmdbuf, SubmitInfo& info, u64 signal_value,
                         bool read_barrier, u64 reflex_id, bool out_of_band, bool present_queue);

    std::unique_ptr<RecordChunk> AcquireChunk();

    /// Moves the full current chunk aside; a new one takes its place, swapped in first so the
    /// current chunk is never null, not even for a fault handler that records on this thread
    /// meanwhile (the draw pipeline's recording thread handles its page faults inline: a null
    /// chunk there crashed with a read at address 0x20018, RecordChunk::Allocate).
    void RetireChunk() {
        auto full = AcquireChunk();
        record_chunk.swap(full);
        if (full) {
            full_chunks.push_back(std::move(full));
        }
    }

    /// The current chunk, never null (a null one is replaced here).
    RecordChunk& CurrentChunk() {
        if (!record_chunk) [[unlikely]] {
            record_chunk = AcquireChunk();
        }
        return *record_chunk;
    }

    void RecorderThread(std::stop_token stoken);

    void SubmitExecution(SubmitInfo& info);

    void PriorityPendingOpsThread(std::stop_token stoken);

private:
    const Instance& instance;
    Semaphore work_semaphore;
    CommandPool command_pool;
    DynamicState dynamic_state;
    SubmitFunc on_submit{};
    vk::CommandBuffer current_cmdbuf;
    GraphicsPushMemo graphics_push_memo;
    vk::Pipeline bound_graphics_pipeline{};
    vk::Pipeline bound_compute_pipeline{};
    BoundIndexState bound_index_buffer{};
    BoundVertexInputCompact bound_vertex_input{};
    BoundVertexBuffersState bound_vertex_buffers{};
    RecorderBindShadow recorder_bind_shadow{};
    BindSkipStats bind_skip_stats{};
    /// bbport: the recording identity state machine (see vk_reflex.h). It applies an accepted
    /// submission identity immediately and keeps it across every allocation of that submission.
    Reflex::RecordingIdentity recording_id;
    /// bbport: set by Record()/CommandBuffer(), cleared when a new command buffer is allocated.
    bool has_recorded_work = false;
    bool is_out_of_band = false;
    bool use_present_queue = false;
    std::condition_variable_any event_cv;
    struct PendingOp {
        Common::UniqueFunction<void> callback;
        u64 gpu_tick;
    };
    std::queue<PendingOp> pending_ops;
    std::recursive_mutex pending_ops_mutex;
    u32 pending_polls = 0; // bbport
    std::atomic<u32> num_pending_ops{0}; ///< bbport: pending_ops.size(), checked without the lock
    std::queue<PendingOp> priority_pending_ops;
    std::mutex priority_pending_ops_mutex;
    std::condition_variable_any priority_pending_ops_cv;
    std::jthread priority_pending_ops_thread;
    RenderState render_state;
    bool is_rendering = false;
    u64 render_pass_seq = 0;
    u64 active_pass_seq = 0;
    // bbport: threaded recording
    std::unique_ptr<RecordChunk> record_chunk;
    std::vector<std::unique_ptr<RecordChunk>> full_chunks;
    std::mutex recorder_mutex;
    std::condition_variable recorder_cv;
    std::condition_variable recorder_idle_cv;
    std::deque<std::unique_ptr<RecordChunk>> recorder_queue;
    std::vector<std::unique_ptr<RecordChunk>> free_chunks;
    bool recorder_busy = false;
    bool recorder_stop = false;
    bool recorder_sync_waiting = false;
    /// A submission wrote buffer memory the CPU will read straight from the mapping: the next submission ends with
    /// a barrier that makes those writes visible to the host.
    std::atomic<bool> host_read_barrier{false};
    /// recorder_queue.size() for lock-free polling. Written by both threads at every hand-off: a cache line of its
    /// own, apart from the flags the recording caller reads on every Record() (direct_mode, recording_threaded).
    alignas(64) std::atomic<size_t> queued_chunks{0};
    char queued_chunks_line[56]{};
    bool recorder_sleeping = false; ///< waiting on recorder_cv (guarded by recorder_mutex)
    bool direct_mode = false; ///< the command buffer is recorded on the caller's thread
    u64 host_copies_issued = 0;
    /// Written by the recording thread after each host copy: a cache line of its own.
    alignas(64) std::atomic<u64> host_copies_done{0};
    char host_copies_done_line[56]{};
    std::atomic<u64> deferred_signals_issued{0}; ///< by the thread recording (A or B)
    std::shared_ptr<std::atomic<u64>> deferred_signals_done =
        std::make_shared<std::atomic<u64>>(0);
    // bbport: whether recorder_thread runs, read on every Record(). std::jthread::joinable()
    // compares thread ids, which on Windows (libc++ over winpthreads) costs two system calls.
    bool recording_threaded{false};
    bool async_submit{false}; ///< BB_ASYNC_SUBMIT (default on with threaded recording; FlushAsync)
    std::jthread recorder_thread;
    tracy::VkCtxScope* profiler_scope{};
};

} // namespace Vulkan
