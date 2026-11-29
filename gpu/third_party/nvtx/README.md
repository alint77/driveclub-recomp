# NVTX3 headers

Header-only NVIDIA Tools Extension (NVTX v3) API, copied unmodified from the `target-windows-x64/nvtx/include`
folder of Nsight Systems 2026.6.1. Licensed Apache-2.0 WITH LLVM-exception (see the SPDX header in each file).

Used only by `BB_NVTX=ON` profiling builds, through `gpu/shim/bbport_nvtx.cpp` (the only file that includes it).
Release builds compile every range away and do not include these headers.
