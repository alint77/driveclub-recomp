// bbport: NVTX recording for profiling builds (bbport_nvtx.h). The only file that includes the NVTX
// headers; empty unless built with BB_NVTX.
#include "bbport_nvtx.h"

#if BB_NVTX
#include <cstdlib>
#include <nvtx3/nvToolsExt.h>

namespace BbNvtx {
namespace {
nvtxDomainHandle_t domain = nullptr;
nvtxEventAttributes_t attrs[Count]{};
nvtxRangeId_t capture_id = 0;
} // namespace

void Init() {
    if (domain) {
        return;
    }
    const char* injection = std::getenv("NVTX_INJECTION64_PATH");
    if (!injection || !injection[0]) {
        return; // no profiler attached: level 0
    }
    int wanted = 1;
    if (const char* env = std::getenv("BB_NVTX"); env && env[0]) {
        wanted = std::atoi(env);
    }
    if (wanted <= 0) {
        return;
    }
    nvtxInitialize(nullptr);
    domain = nvtxDomainCreateA("bb");
    for (std::uint32_t i = 0; i < Count; ++i) {
        auto& a = attrs[i];
        a.version = NVTX_VERSION;
        a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        a.colorType = NVTX_COLOR_ARGB;
        a.color = kRanges[i].color;
        a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
        a.message.registered = nvtxDomainRegisterStringA(domain, kRanges[i].name);
        a.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    }
    level = wanted;
}

void Push(Range r, std::uint64_t payload) noexcept {
    nvtxEventAttributes_t a = attrs[r];
    a.payload.ullValue = payload;
    nvtxDomainRangePushEx(domain, &a);
}

void Pop() noexcept {
    nvtxDomainRangePop(domain);
}

void MarkEvent(Range r, std::uint64_t payload) noexcept {
    nvtxEventAttributes_t a = attrs[r];
    a.payload.ullValue = payload;
    nvtxDomainMarkEx(domain, &a);
}

void CaptureBegin() noexcept {
    if (!domain || capture_id) {
        return;
    }
    nvtxEventAttributes_t a{};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.colorType = NVTX_COLOR_ARGB;
    a.color = 0xFF000000;
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = nvtxDomainRegisterStringA(domain, "capture");
    capture_id = nvtxDomainRangeStartEx(domain, &a);
}

void CaptureEnd() noexcept {
    if (capture_id) {
        nvtxDomainRangeEnd(domain, capture_id);
        capture_id = 0;
    }
}

void NameThread(std::uint32_t tid, const char* name) noexcept {
    if (domain) {
        nvtxNameOsThreadA(tid, name);
    }
}

} // namespace BbNvtx
#endif
