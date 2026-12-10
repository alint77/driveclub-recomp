// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
//
// bbport: faster DLSS Super Resolution on GeForce RTX 20 (Turing). NVIDIA's sm_75 builds of some
// of its CUDA kernels are slow; a pack built on this PC from the user's own nvngx_dlss.dll (not
// distributed) has better builds of the same kernels, with the same output to the byte. The DLL
// stays untouched. No NVIDIA code is in this source, and without the pack nothing changes.
//
//   <exe>/dlss_sm75/HHHHHHHHHHHHHHHH.cubin   named after the fat binary it replaces (its FNV-1a
//                                            hash), so another DLL version's kernels never match
//
//   BB_DLSS_OPT=0       off: NVIDIA's own kernels
//   BB_DLSS_PACK=dir    the pack is elsewhere

#pragma once

#include <filesystem>

#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan::DlssTuring {

/// Reads the pack from `directory` on an RTX 20. Before NGX starts.
void Enable(const std::filesystem::path& directory, vk::PhysicalDevice physical);

/// The vkGetDeviceProcAddr for NGX: `real`, or a wrapper that swaps the kernels.
PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real);

/// After a DLSS feature was created: logs how many kernels were swapped for it.
void Report();

} // namespace Vulkan::DlssTuring
