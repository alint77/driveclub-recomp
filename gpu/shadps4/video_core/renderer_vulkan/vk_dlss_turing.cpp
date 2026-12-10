// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/vk_dlss_turing.h"

#ifdef _WIN32

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <unordered_map>
#include <vector>

#include "common/types.h"

namespace Vulkan::DlssTuring {

namespace {

using Blob = std::vector<char>;

struct State {
    std::unordered_map<u64, Blob> kernels; ///< by the hash of what they replace; fixed once read
    std::atomic<int> swapped{};
    PFN_vkGetDeviceProcAddr get_proc{};
    PFN_vkCreateCuModuleNVX create_module{};
};

State& S() {
    static State* const state = new State; // NGX may still make calls during process exit
    return *state;
}

/// The hash of a CUDA fat binary, or 0 when `data` is not one.
u64 Hash(const void* data, size_t size) {
    struct Header {
        u32 magic;
        u16 version, header_size;
        u64 payload_size;
    } header;
    if (!data || size < sizeof(header)) {
        return 0;
    }
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != 0xba55ed50 || header.header_size > size ||
        header.payload_size > size - header.header_size) {
        return 0;
    }
    u64 hash = 0xcbf29ce484222325;
    const auto* const bytes = static_cast<const u8*>(data);
    for (u64 i = 0; i < header.header_size + header.payload_size; ++i) {
        hash = (hash ^ bytes[i]) * 0x100000001b3;
    }
    return hash;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateModule(VkDevice device, const VkCuModuleCreateInfoNVX* info,
                                            const VkAllocationCallbacks* allocator,
                                            VkCuModuleNVX* module) {
    auto& s = S();
    if (const auto it = s.kernels.find(Hash(info->pData, info->dataSize)); it != s.kernels.end()) {
        VkCuModuleCreateInfoNVX swapped = *info;
        swapped.pData = it->second.data();
        swapped.dataSize = it->second.size();
        const VkResult result = s.create_module(device, &swapped, allocator, module);
        if (result == VK_SUCCESS) {
            ++s.swapped;
            return result;
        }
        std::printf("DLSS (RTX 20): kernel %016llx failed (%d), using NVIDIA's\n",
                    static_cast<unsigned long long>(it->first), int(result));
    }
    return s.create_module(device, info, allocator, module);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetProc(VkDevice device, const char* name) {
    auto& s = S();
    const PFN_vkVoidFunction real = s.get_proc(device, name);
    if (real && std::strcmp(name, "vkCreateCuModuleNVX") == 0) {
        s.create_module = reinterpret_cast<PFN_vkCreateCuModuleNVX>(real);
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateModule);
    }
    return real;
}

} // namespace

void Enable(const std::filesystem::path& directory, vk::PhysicalDevice physical) {
    auto& s = S();
    const auto properties = physical.getProperties();
    // TU102, TU104 and TU106: RTX 20. The pack's code runs on sm_75 only.
    const bool turing = properties.vendorID == 0x10de && properties.deviceID >= 0x1e00 &&
                        properties.deviceID < 0x1f80;
    const char* const setting = std::getenv("BB_DLSS_OPT");
    if (!turing || !s.kernels.empty() || (setting && setting[0] == '0')) {
        return;
    }
    std::filesystem::path pack = directory / "dlss_sm75";
    if (const char* env = std::getenv("BB_DLSS_PACK"); env && env[0]) {
        pack = env;
    }
    std::error_code error;
    for (std::filesystem::directory_iterator it{pack, error}, end; !error && it != end;
         it.increment(error)) {
        if (it->path().extension() != ".cubin") {
            continue;
        }
        const std::string name = it->path().stem().string();
        char* last{};
        const u64 hash = std::strtoull(name.c_str(), &last, 16);
        std::ifstream file(it->path(), std::ios::binary);
        Blob blob(std::istreambuf_iterator<char>(file), {});
        if (name.size() == 16 && !*last && hash != 0 && blob.size() > 64) {
            s.kernels.emplace(hash, std::move(blob));
        }
    }
    if (!s.kernels.empty()) {
        std::printf("DLSS (RTX 20): %zu optimised kernels\n", s.kernels.size());
    }
}

PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real) {
    if (S().kernels.empty()) {
        return real;
    }
    S().get_proc = real;
    return &GetProc;
}

void Report() {
    // NVIDIA's own when the DLL is another version: worth seeing in the log.
    if (!S().kernels.empty()) {
        std::printf("DLSS (RTX 20): %d kernels swapped for optimised ones\n", S().swapped.exchange(0));
    }
}

} // namespace Vulkan::DlssTuring

#else

namespace Vulkan::DlssTuring {
void Enable(const std::filesystem::path&, vk::PhysicalDevice) {}
PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real) {
    return real;
}
void Report() {}
} // namespace Vulkan::DlssTuring

#endif
