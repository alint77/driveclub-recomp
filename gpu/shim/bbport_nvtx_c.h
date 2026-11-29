/* bbport: the NVTX capture window for C callers (the benchmark). No-op unless built with BB_NVTX and
 * profiled: see bbport_nvtx.h. */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* begin != 0 opens the "capture" range, 0 closes it. */
void bbgpu_nvtx_capture(int begin);
#ifdef __cplusplus
}
#endif
