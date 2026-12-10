// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/vk_dlssg_turing.h"

#ifdef _WIN32

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace Vulkan::DlssgTuring {

namespace {

// Everything below is for nvngx_dlssg.dll 310.9.16.0 only; another version is left alone.
constexpr u32 KernelCount = 71;

// Where each kernel's fat binary is in the loaded DLL.
constexpr std::array<u32, KernelCount> KernelRva{
    0x18eb40, 0x1c2d80, 0x1c3110, 0x1c4170, 0x1c5680, 0x1c6b00, 0x1c7ff0, 0x1c92e0, 0x1c9b20,
    0x1cb1a0, 0x1cc590, 0x1cd5f0, 0x1ce910, 0x1cfda0, 0x1d15f0, 0x1fc220, 0x31dd60, 0x4cd310,
    0x5a3de0, 0x5b84a0, 0x5f6aa0, 0x62a920, 0x62e9a0, 0x62f190, 0x6304f0, 0x6350d0, 0x637d70,
    0x63b710, 0x63e350, 0x63ec50, 0x63f4c0, 0x642100, 0x642a00, 0x643270, 0x644f40, 0x647040,
    0x649170, 0x649a70, 0x64a2e0, 0x677cf0, 0x682940, 0x689200, 0x68a3c0, 0x68ce20, 0x690210,
    0x691a60, 0x693270, 0x6a2a20, 0x6babc0, 0x6bdf90, 0x6c0d80, 0x6c2010, 0x6c5210, 0x6c6c10,
    0x6ca520, 0x6cc920, 0x6ce740, 0x6cf710, 0x6d8e00, 0x6dc9c0, 0x6ea700, 0x6f0cc0, 0x6f91e0,
    0x6fcda0, 0x70b000, 0x711640, 0x7130b0, 0x714b10, 0x716990, 0x7190b0, 0x71add0,
};

// The kernels whose launches the optimised pack changes.
constexpr int Pooling = 22;
constexpr int Fusable = 55;  // runs just before Fused
constexpr int Fused = 40;    // one launch for both with fused_40.cubin
constexpr bool IsAdd(int id) {
    return id == 18 || id == 32 || id == 37;
}
constexpr bool IsUpscale(int id) {
    return id == 17 || id == 31 || id == 36; // merged into the add that reads its result
}
constexpr bool IsWarp(int id) {
    return id == 40 || id == 47 || id == 48;
}

struct Patch {
    u32 rva;
    std::vector<u8> from, to;
};

// The GPU generation checks (0x190: RTX 40), and the output's "lite" model (preset C).
const std::vector<Patch> GatePatches{
    {0x13fc0, {0xb8, 0x90, 0x01, 0x00, 0x00}, {0xb8, 0x60, 0x01, 0x00, 0x00}},
    {0x18213,
     {0xc7, 0x44, 0x24, 0x3c, 0x90, 0x01, 0x00, 0x00},
     {0xc7, 0x44, 0x24, 0x3c, 0x60, 0x01, 0x00, 0x00}},
    {0x4e7f0, {0x7e, 0x23}, {0x90, 0x90}},
    {0x4e931, {0x7e, 0x20}, {0x90, 0x90}},
};
const std::vector<Patch> PresetCPatches{
    {0x3431f, {0x0f, 0x95, 0xc1, 0x88, 0x4b, 0x67}, {0xc6, 0x43, 0x67, 0x01, 0x90, 0x90}},
    {0x34325, {0x74, 0x0b}, {0x90, 0x90}},
    {0x3432c, {0x0f, 0x95, 0xc0}, {0xb0, 0x01, 0x90}},
};

using Blob = std::vector<char>;

/// A launch held back to be merged with the one after it.
struct Held {
    VkCommandBuffer command{};
    VkCuLaunchInfoNVX info{};
    std::vector<u8> params;
    int id{};
    u64 source{}, target{};
    u32 height{}, width{};
};

struct State {
    bool enabled{}, optimised{}, rgba8{};
    std::string problem;
    uintptr_t base{};
    size_t size{};
    std::array<Blob, KernelCount> kernels;
    std::array<bool, KernelCount> replaced{};
    Blob fused;
    u32 width{}, height{};

    std::mutex mutex;
    std::unordered_map<VkCuModuleNVX, int> modules;
    std::unordered_map<VkCuFunctionNVX, int> functions;
    std::unordered_map<VkCuModuleNVX, VkCuModuleNVX> fused_modules;
    std::unordered_map<VkCuFunctionNVX, VkCuFunctionNVX> fused_functions;
    std::unordered_set<VkImage> narrowed; ///< images made 8-bit
    Held held;
    bool reported{};

    PFN_vkGetDeviceProcAddr get_proc{};
    PFN_vkCreateCuModuleNVX create_module{};
    PFN_vkCreateCuFunctionNVX create_function{};
    PFN_vkDestroyCuModuleNVX destroy_module{};
    PFN_vkDestroyCuFunctionNVX destroy_function{};
    PFN_vkCmdCuLaunchKernelNVX launch{};
    PFN_vkCmdPipelineBarrier barrier{};
    PFN_vkCreateImage create_image{};
    PFN_vkCreateImageView create_view{};
    PFN_vkDestroyImage destroy_image{};
};

State& S() {
    static State* const state = new State; // NGX may still destroy handles during process exit
    return *state;
}

bool EnvIs(const char* name, char value) {
    const char* env = std::getenv(name);
    return env && (env[0] | 0x20) == (value | 0x20);
}

Blob ReadFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return Blob(std::istreambuf_iterator<char>(file), {});
}

template <typename T>
T Load(const u8* from) {
    T value;
    std::memcpy(&value, from, sizeof(T));
    return value;
}

bool Matches(const std::vector<Patch>& patches) {
    return std::ranges::all_of(patches, [](const Patch& patch) {
        return std::memcmp(reinterpret_cast<const void*>(S().base + patch.rva), patch.from.data(),
                           patch.from.size()) == 0;
    });
}

void Apply(const std::vector<Patch>& patches) {
    for (const auto& patch : patches) {
        void* const at = reinterpret_cast<void*>(S().base + patch.rva);
        DWORD old{};
        if (VirtualProtect(at, patch.to.size(), PAGE_EXECUTE_READWRITE, &old)) {
            std::memcpy(at, patch.to.data(), patch.to.size());
            VirtualProtect(at, patch.to.size(), old, &old);
            FlushInstructionCache(GetCurrentProcess(), at, patch.to.size());
        }
    }
}

/// The parameter block of a launch made with VK_CU "extra" pointers (CU_LAUNCH_PARAM_*).
std::pair<const u8*, size_t> Params(const VkCuLaunchInfoNVX& info) {
    const u8* data{};
    size_t size{};
    for (int i = 0; info.pExtras && i < 8; i += 2) {
        const auto key = reinterpret_cast<uintptr_t>(info.pExtras[i]);
        if (key == 0) {
            break;
        }
        if (key == 1) {
            data = static_cast<const u8*>(info.pExtras[i + 1]);
        } else if (key == 2) {
            size = *static_cast<const size_t*>(info.pExtras[i + 1]);
        }
    }
    return {data, size};
}

void Launch(VkCommandBuffer command, VkCuLaunchInfoNVX info, const void* data, size_t size) {
    const void* const extras[]{reinterpret_cast<const void*>(1), data,
                               reinterpret_cast<const void*>(2), &size, nullptr};
    info.pExtras = extras;
    S().launch(command, &info);
}

/// Records the held launch by itself. NGX's own barrier after it came too early: one of ours.
void FlushHeld() {
    auto& held = S().held;
    if (!held.command) {
        return;
    }
    Launch(held.command, held.info, held.params.data(), held.params.size());
    const VkMemoryBarrier done{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_MEMORY_WRITE_BIT,
                               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    S().barrier(held.command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &done, 0, nullptr, 0, nullptr);
    held.command = nullptr;
}

void Hold(VkCommandBuffer command, const VkCuLaunchInfoNVX& info, int id, const u8* data,
          size_t size) {
    FlushHeld();
    auto& held = S().held;
    held.command = command;
    held.info = info;
    held.id = id;
    held.params.assign(data, data + size);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateModule(VkDevice device, const VkCuModuleCreateInfoNVX* info,
                                            const VkAllocationCallbacks* allocator,
                                            VkCuModuleNVX* module) {
    auto& s = S();
    int id = -1;
    const auto address = reinterpret_cast<uintptr_t>(info->pData);
    if (address >= s.base && address < s.base + s.size) {
        const auto it = std::ranges::find(KernelRva, u32(address - s.base));
        if (it != KernelRva.end()) {
            id = int(it - KernelRva.begin());
        }
    }
    if (id < 0) { // DLSS Super Resolution's, or nothing this pack knows
        const VkResult result = s.create_module(device, info, allocator, module);
        if (result == VK_SUCCESS) {
            std::scoped_lock lock{s.mutex};
            s.modules.erase(*module);
        }
        return result;
    }
    VkCuModuleCreateInfoNVX swapped = *info;
    swapped.pData = s.kernels[id].data();
    swapped.dataSize = s.kernels[id].size();
    const VkResult result = s.create_module(device, &swapped, allocator, module);
    if (result != VK_SUCCESS) {
        std::printf("DLSS FG (RTX 20): kernel %d failed (%d)\n", id, int(result));
        return result;
    }
    std::scoped_lock lock{s.mutex};
    s.modules[*module] = id;
    if (id == Fused && !s.fused.empty()) {
        swapped.pData = s.fused.data();
        swapped.dataSize = s.fused.size();
        VkCuModuleNVX companion{};
        if (s.create_module(device, &swapped, allocator, &companion) == VK_SUCCESS) {
            s.fused_modules[*module] = companion;
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateFunction(VkDevice device,
                                              const VkCuFunctionCreateInfoNVX* info,
                                              const VkAllocationCallbacks* allocator,
                                              VkCuFunctionNVX* function) {
    auto& s = S();
    const VkResult result = s.create_function(device, info, allocator, function);
    if (result != VK_SUCCESS) {
        return result;
    }
    std::scoped_lock lock{s.mutex};
    s.functions.erase(*function);
    if (const auto it = s.modules.find(info->module); it != s.modules.end()) {
        s.functions[*function] = it->second;
    }
    if (const auto it = s.fused_modules.find(info->module); it != s.fused_modules.end()) {
        VkCuFunctionCreateInfoNVX companion_info = *info;
        companion_info.module = it->second;
        VkCuFunctionNVX companion{};
        if (s.create_function(device, &companion_info, allocator, &companion) == VK_SUCCESS) {
            s.fused_functions[*function] = companion;
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyFunction(VkDevice device, VkCuFunctionNVX function,
                                           const VkAllocationCallbacks* allocator) {
    auto& s = S();
    std::scoped_lock lock{s.mutex};
    s.functions.erase(function);
    if (const auto it = s.fused_functions.find(function); it != s.fused_functions.end()) {
        s.destroy_function(device, it->second, allocator);
        s.fused_functions.erase(it);
    }
    s.destroy_function(device, function, allocator);
}

VKAPI_ATTR void VKAPI_CALL DestroyModule(VkDevice device, VkCuModuleNVX module,
                                         const VkAllocationCallbacks* allocator) {
    auto& s = S();
    std::scoped_lock lock{s.mutex};
    s.modules.erase(module);
    if (const auto it = s.fused_modules.find(module); it != s.fused_modules.end()) {
        s.destroy_module(device, it->second, allocator);
        s.fused_modules.erase(it);
    }
    s.destroy_module(device, module, allocator);
}

/// The held kernel 55 and this kernel 40, as one launch. False when they do not fit together.
bool LaunchFused(VkCommandBuffer command, VkCuLaunchInfoNVX info, const u8* data, size_t size) {
    auto& s = S();
    auto& held = s.held;
    const auto function = s.fused_functions.find(info.function);
    if (held.command != command || held.id != Fusable || size != 240 ||
        function == s.fused_functions.end()) {
        return false;
    }
    const u8* const first = held.params.data();
    const auto low_w = Load<u32>(first + 8), low_h = Load<u32>(first + 12);
    if (Load<u32>(data + 112) != low_w || Load<u32>(data + 116) != low_h ||
        Load<u32>(data + 120) != 2 * low_w || Load<u32>(data + 124) != 2 * low_h) {
        return false;
    }
    std::array<u8, 240 + 16 + 8> params;
    std::memcpy(params.data(), data, 240);
    std::memcpy(params.data() + 240, first + 16, 16);
    std::memcpy(params.data() + 256, first, 8);
    held.command = nullptr;
    info.function = function->second;
    info.blockDimX = 256;
    info.blockDimY = info.blockDimZ = 1;
    Launch(command, info, params.data(), params.size());
    return true;
}

VKAPI_ATTR void VKAPI_CALL CmdLaunch(VkCommandBuffer command, const VkCuLaunchInfoNVX* info) {
    auto& s = S();
    std::scoped_lock lock{s.mutex};
    const auto it = s.functions.find(info->function);
    const int id = it != s.functions.end() ? it->second : -1;
    if (id < 0 || !s.optimised) {
        s.launch(command, info);
        return;
    }
    const auto [data, size] = Params(*info);
    VkCuLaunchInfoNVX launch = *info;
    if (id == Fusable && data && size == 88 && !s.fused_functions.empty()) {
        Hold(command, *info, id, data, size);
        return;
    }
    if (IsUpscale(id) && data && size == 40 && s.replaced[18] && s.replaced[32] &&
        s.replaced[37]) {
        Hold(command, *info, id, data, size);
        auto& held = s.held;
        held.source = Load<u64>(data);
        held.target = Load<u64>(data + 8);
        held.height = Load<u32>(data + 16);
        held.width = Load<u32>(data + 20);
        return;
    }
    if (id == Fused && data && LaunchFused(command, launch, data, size)) {
        return;
    }
    if (!s.replaced[id]) {
        FlushHeld();
        s.launch(command, info);
        return;
    }
    if (IsWarp(id)) {
        launch.blockDimX = 256;
        launch.blockDimY = launch.blockDimZ = 1;
    }
    if (data && (id == Pooling || IsAdd(id))) {
        const auto w = Load<s32>(data + 24), h = Load<s32>(data + 28), c = Load<s32>(data + 32);
        launch.gridDimX = u32(w * (c / 8) + 63) / 64;
        launch.gridDimY = u32(h + 3) / 4;
        launch.gridDimZ = 1;
        launch.blockDimX = 64;
        launch.blockDimY = 4;
        launch.blockDimZ = 1;
    }
    if (data && IsAdd(id)) {
        // The add's own parameters, then the picture to upscale into its first operand, if any.
        struct {
            u8 original[56];
            u64 source;
            u32 height, width;
        } params{};
        static_assert(sizeof(params) == 72);
        std::memcpy(params.original, data, 52);
        auto& held = s.held;
        if (held.command == command && IsUpscale(held.id) &&
            held.target == Load<u64>(data + 8) && held.source != Load<u64>(data + 16)) {
            params.source = held.source;
            params.height = held.height;
            params.width = held.width;
            held.command = nullptr;
        }
        FlushHeld();
        Launch(command, launch, &params, sizeof(params));
        return;
    }
    FlushHeld();
    s.launch(command, &launch);
}

// BB_DLSSG_RGBA8: DLSS-G's copies of the backbuffer are RGBA16F; the game's is 8-bit.
VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo* info,
                                           const VkAllocationCallbacks* allocator, VkImage* image) {
    auto& s = S();
    VkImageCreateInfo changed = *info;
    const bool narrow = s.width && info->format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                        info->extent.width == s.width && info->extent.height == s.height;
    if (narrow) {
        changed.format = VK_FORMAT_R8G8B8A8_UNORM;
    }
    const VkResult result = s.create_image(device, &changed, allocator, image);
    if (narrow && result == VK_SUCCESS) {
        std::scoped_lock lock{s.mutex};
        s.narrowed.insert(*image);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateView(VkDevice device, const VkImageViewCreateInfo* info,
                                          const VkAllocationCallbacks* allocator,
                                          VkImageView* view) {
    auto& s = S();
    VkImageViewCreateInfo changed = *info;
    {
        std::scoped_lock lock{s.mutex};
        if (info->format == VK_FORMAT_R16G16B16A16_SFLOAT && s.narrowed.contains(info->image)) {
            changed.format = VK_FORMAT_R8G8B8A8_UNORM;
        }
    }
    return s.create_view(device, &changed, allocator, view);
}

VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice device, VkImage image,
                                        const VkAllocationCallbacks* allocator) {
    auto& s = S();
    {
        std::scoped_lock lock{s.mutex};
        s.narrowed.erase(image);
    }
    s.destroy_image(device, image, allocator);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetProc(VkDevice device, const char* name) {
    auto& s = S();
    const PFN_vkVoidFunction real = s.get_proc(device, name);
    if (!real) {
        return real;
    }
    if (!s.barrier) {
        s.barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
            s.get_proc(device, "vkCmdPipelineBarrier"));
    }
    const auto wrap = [&](const char* wanted, auto& original, auto replacement) {
        if (std::strcmp(name, wanted) != 0) {
            return false;
        }
        original = reinterpret_cast<std::remove_reference_t<decltype(original)>>(real);
        return replacement != nullptr;
    };
#define BB_WRAP(entry, original, replacement)                                                      \
    if (wrap(entry, s.original, &replacement)) {                                                   \
        return reinterpret_cast<PFN_vkVoidFunction>(&replacement);                                 \
    }
    BB_WRAP("vkCreateCuModuleNVX", create_module, CreateModule)
    BB_WRAP("vkCreateCuFunctionNVX", create_function, CreateFunction)
    BB_WRAP("vkDestroyCuModuleNVX", destroy_module, DestroyModule)
    BB_WRAP("vkDestroyCuFunctionNVX", destroy_function, DestroyFunction)
    BB_WRAP("vkCmdCuLaunchKernelNVX", launch, CmdLaunch)
    if (s.rgba8) {
        BB_WRAP("vkCreateImage", create_image, CreateImage)
        BB_WRAP("vkCreateImageView", create_view, CreateView)
        BB_WRAP("vkDestroyImage", destroy_image, DestroyImage)
    }
#undef BB_WRAP
    return real;
}

bool Fail(const char* reason) {
    S().problem = reason;
    std::printf("DLSS FG (RTX 20): off, %s\n", reason);
    return false;
}

} // namespace

bool Enable(const std::filesystem::path& directory, vk::PhysicalDevice physical) {
    auto& s = S();
    if (s.enabled) {
        return true;
    }
    const auto properties = physical.getProperties();
    // TU102, TU104 and TU106: RTX 20 (the GTX 16 has no tensor cores). The pack's code runs on
    // sm_75 only; newer GPUs use the DLL as it is.
    const bool turing =
        properties.vendorID == 0x10de && properties.deviceID >= 0x1e00 && properties.deviceID < 0x1f80;
    if (!turing || EnvIs("BB_DLSSG_SM75", '0')) {
        return false;
    }
    std::filesystem::path pack = directory / "dlssg_sm75";
    if (const char* env = std::getenv("BB_DLSSG_PACK"); env && env[0]) {
        pack = env;
    }
    std::error_code error;
    if (!std::filesystem::is_directory(pack, error)) {
        return Fail("the kernel pack (dlssg_sm75) is not installed");
    }
    char name[32];
    for (u32 i = 0; i < KernelCount; ++i) {
        std::snprintf(name, sizeof(name), "%02u.cubin", i);
        s.kernels[i] = ReadFile(pack / name);
        if (s.kernels[i].empty()) {
            return Fail("the kernel pack (dlssg_sm75) is incomplete");
        }
    }
    const HMODULE module = LoadLibraryW((directory / L"nvngx_dlssg.dll").c_str());
    if (!module) {
        return Fail("nvngx_dlssg.dll is not installed");
    }
    s.base = reinterpret_cast<uintptr_t>(module);
    const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(s.base);
    s.size = reinterpret_cast<const IMAGE_NT_HEADERS*>(s.base + dos->e_lfanew)
                 ->OptionalHeader.SizeOfImage;
    const bool preset_c = !EnvIs("BB_DLSSG_PRESET", 'a');
    const bool known =
        s.size > KernelRva.back() + 16 &&
        std::ranges::all_of(KernelRva,
                            [&](u32 rva) {
                                return *reinterpret_cast<const u32*>(s.base + rva) == 0xba55ed50;
                            }) &&
        Matches(GatePatches) && Matches(PresetCPatches);
    if (!known) {
        return Fail("nvngx_dlssg.dll is not version 310.9.16.0, which the kernel pack is for");
    }
    int count = 0;
    if (!EnvIs("BB_DLSSG_OPT", '0')) {
        for (u32 i = 0; i < KernelCount; ++i) {
            std::snprintf(name, sizeof(name), "%02u.cubin", i);
            if (auto blob = ReadFile(pack / "opt" / name); !blob.empty()) {
                s.kernels[i] = std::move(blob);
                s.replaced[i] = true;
                ++count;
            }
        }
        s.fused = ReadFile(pack / "opt" / "fused_40.cubin");
        s.optimised = count != 0;
    }
    s.rgba8 = EnvIs("BB_DLSSG_RGBA8", '1');
    Apply(GatePatches);
    if (preset_c) {
        Apply(PresetCPatches);
    }
    s.enabled = true;
    std::printf("DLSS FG (RTX 20): %u kernels, %d optimised, preset %s%s\n", KernelCount, count,
                preset_c ? "C" : "A", s.rgba8 ? ", 8-bit history" : "");
    return true;
}

std::string Problem() {
    return S().problem;
}

PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real) {
    if (!S().enabled) {
        return real;
    }
    S().get_proc = real;
    return &GetProc;
}

void SetOutputSize(u32 width, u32 height) {
    S().width = width;
    S().height = height;
}

void Flush(vk::CommandBuffer command) {
    auto& s = S();
    if (!s.enabled) {
        return;
    }
    std::scoped_lock lock{s.mutex};
    if (s.held.command == VkCommandBuffer(command)) {
        FlushHeld();
    }
}

} // namespace Vulkan::DlssgTuring

#else

namespace Vulkan::DlssgTuring {
bool Enable(const std::filesystem::path&, vk::PhysicalDevice) {
    return false;
}
std::string Problem() {
    return {};
}
PFN_vkGetDeviceProcAddr Wrap(PFN_vkGetDeviceProcAddr real) {
    return real;
}
void SetOutputSize(u32, u32) {}
void Flush(vk::CommandBuffer) {}
} // namespace Vulkan::DlssgTuring

#endif
