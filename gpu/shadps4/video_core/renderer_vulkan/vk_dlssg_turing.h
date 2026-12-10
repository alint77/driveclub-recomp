// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
//
// bbport: DLSS Frame Generation on GeForce RTX 20 (Turing). nvngx_dlssg.dll ships its network as
// CUDA kernels for RTX 40/50 only; with a kernel pack built on this PC from the user's own DLL
// (not distributed) the same network, same weights, runs on sm_75. The DLL stays untouched on
// disk. No NVIDIA code is in this source, and without the pack nothing changes.
//
//   <exe>/dlssg_sm75/NN.cubin       the DLL's kernels for sm_75
//   <exe>/dlssg_sm75/opt/NN.cubin   optimised replacements (and fused_40.cubin)
//
//   BB_DLSSG_SM75=0      off (as on a stock RTX 20: DLSS Frame Generation unavailable)
//   BB_DLSSG_PACK=dir    the pack is elsewhere
//   BB_DLSSG_OPT=0       without the optimised kernels
//   BB_DLSSG_PRESET=a    the DLL's default model instead of the lighter preset C
//   BB_DLSSG_RGBA8=1     8-bit history (faster; differs by at most 1/255)

#pragma once

#include <filesystem>
#include <string>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan::DlssgTuring {

/// Before the bridge asks NGX what this GPU supports. `directory`: where nvngx_dlssg.dll is.
/// True when Frame Generation was set up for this GPU.
bool Enable(const std::filesystem::path& directory, vk::PhysicalDevice physical);

/// Why Frame Generation is unavailable on an RTX 20; empty on other GPUs or when enabled.
std::string Problem();

/// The vkGetDeviceProcAddr for NGX: `real`, or a wrapper that swaps the kernels.
PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real);

/// The backbuffer size, before the feature is created.
void SetOutputSize(u32 width, u32 height);

/// After NGX recorded an evaluation: records the launch that still waits for its partner.
void Flush(vk::CommandBuffer command);

} // namespace Vulkan::DlssgTuring
