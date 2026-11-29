// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bit>
#include <span>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan {

/// Tracks graphics push descriptors for set zero on one scheduler. The caller resets it when
/// the command buffer changes or graphics descriptors can be changed outside the tracked push.
class GraphicsPushMemo {
public:
    struct Comparison {
        u64 changed{};
        bool supported{};
        bool comparable{};
    };

    void Reset() noexcept {
        layout = vk::PipelineLayout{};
    }

    [[nodiscard]] Comparison Observe(vk::PipelineLayout current_layout,
                                     std::span<const vk::WriteDescriptorSet> writes) noexcept {
        if (writes.empty() || writes.size() > previous.size()) {
            Reset();
            return {};
        }
        bool comparable = layout == current_layout && count == writes.size();
        u64 changed = 0;
        u32 i = 0;
        u32 last_binding = 0;
        for (const auto& write : writes) {
            // A single element at a unique binding can be omitted independently.
            if (write.pNext || write.descriptorCount != 1 || write.dstArrayElement != 0 ||
                (i != 0 && write.dstBinding <= last_binding)) {
                Reset();
                return {};
            }
            Entry entry{.binding = write.dstBinding, .type = write.descriptorType};
            using Type = vk::DescriptorType;
            switch (write.descriptorType) {
            case Type::eUniformBuffer:
            case Type::eStorageBuffer: {
                if (!write.pBufferInfo) {
                    Reset();
                    return {};
                }
                const auto& info = *write.pBufferInfo;
                entry.value = {std::bit_cast<u64>(info.buffer), info.offset, info.range};
                break;
            }
            case Type::eSampler:
            case Type::eCombinedImageSampler:
            case Type::eSampledImage:
            case Type::eStorageImage:
            case Type::eInputAttachment: {
                if (!write.pImageInfo) {
                    Reset();
                    return {};
                }
                const auto& info = *write.pImageInfo;
                entry.value = {std::bit_cast<u64>(info.imageView),
                               std::bit_cast<u64>(info.sampler), u64(info.imageLayout)};
                break;
            }
            case Type::eUniformTexelBuffer:
            case Type::eStorageTexelBuffer:
                if (!write.pTexelBufferView) {
                    Reset();
                    return {};
                }
                entry.value[0] = std::bit_cast<u64>(*write.pTexelBufferView);
                break;
            default:
                Reset();
                return {};
            }
            auto& saved = previous[i];
            comparable &= saved.binding == entry.binding && saved.type == entry.type;
            if (!comparable || saved.value != entry.value) {
                changed |= 1ull << i;
                saved = entry;
            }
            last_binding = write.dstBinding;
            ++i;
        }
        layout = current_layout;
        count = i;
        return {changed, true, comparable};
    }

private:
    struct Entry {
        u32 binding{};
        vk::DescriptorType type{};
        std::array<u64, 3> value{};
    };
    vk::PipelineLayout layout{};
    u32 count{};
    std::array<Entry, 64> previous{};
};

} // namespace Vulkan
