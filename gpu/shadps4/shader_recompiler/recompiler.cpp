// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdio>
#include <cstdlib>
#include "common/logging/classes.h"
#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/structured_control_flow.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/post_order.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/depth_size_fix.h"

extern "C" void bb_shader_stats_write(const char* line);

namespace Shader {

IR::BlockList GenerateBlocks(const IR::AbstractSyntaxList& syntax_list) {
    size_t num_syntax_blocks{};
    for (const auto& [_, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            ++num_syntax_blocks;
        }
    }
    IR::BlockList blocks{};
    blocks.reserve(num_syntax_blocks);
    for (const auto& [data, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            blocks.push_back(data.block);
        }
    }
    return blocks;
}

void EmitControlFlowGraph(IR::Program& program, Pools& pools, Gcn::CFG& cfg,
                          RuntimeInfo& runtime_info, const Profile& profile) {
    Gcn::Translator translator{program.info, runtime_info, profile};
    for (auto& block : cfg) {
        const u32 start = block.begin_index;
        const u32 size = block.end_index - start + 1;
        auto* ir_block = pools.block_pool.Create(pools.inst_pool);
        ir_block->cfg_block = &block;
        block.ir_block = ir_block;
        translator.Translate(ir_block, block.begin, block.cond,
                             std::span{program.ins_list}.subspan(start, size));
        program.blocks.push_back(ir_block);
    }
    translator.EmitPrologue(program.blocks.front());
    ASSERT_MSG(!program.info.translation_failed, "Shader translation has failed");
    for (auto& block : cfg) {
        auto* ir_block = block.ir_block;
        if (block.branch_true) {
            auto* true_block = block.branch_true->ir_block;
            ir_block->AddBranch(true_block);
        }
        if (block.branch_false) {
            auto* false_block = block.branch_false->ir_block;
            ir_block->AddBranch(false_block);
        }
    }
    program.post_order_blocks = Shader::IR::PostOrder(program.blocks.front());
}

IR::Program TranslateProgram(const std::span<const u32>& code_in, Pools& pools, Info& info,
                             RuntimeInfo& runtime_info, const Profile& profile) {
    // The depth conversion shader hard codes a 960x540 buffer; read the real size instead.
    std::vector<u32> depth_fixed;
    std::span<const u32> code = code_in;
    if (Gcn::ApplyDepthSizeFix(code_in, depth_fixed)) {
        LOG_INFO(Render_Recompiler, "Depth conversion shader {:#x}: reading the buffer size from its descriptor",
                 info.pgm_hash);
        code = depth_fixed;
    }

    // Ensure first instruction is expected.
    constexpr u32 token_mov_vcchi = 0xBEEB03FF;
    if (code[0] != token_mov_vcchi) {
        LOG_WARNING(Render_Recompiler, "First instruction is not s_mov_b32 vcc_hi, #imm");
    }

    Gcn::GcnCodeSlice slice(code.data(), code.data() + code.size());
    Gcn::GcnDecodeContext decoder;

    // Decode and save instructions
    IR::Program program{info};
    program.ins_list.reserve(code.size());
    while (!slice.atEnd()) {
        program.ins_list.emplace_back(decoder.decodeInstruction(slice));
    }

    // Clear any previous pooled data.
    pools.ReleaseContents();

    // Create control flow graph
    Common::ObjectPool<Gcn::Block> gcn_block_pool{64};
    Gcn::CFG cfg{gcn_block_pool, program.ins_list};
    EmitControlFlowGraph(program, pools, cfg, runtime_info, profile);

    // On NVIDIA GPUs HW interpolation of clip distance values seems broken, and we need to emulate
    // it with expensive discard in PS.
    Shader::InjectClipDistanceAttributes(program, runtime_info);

    // Run optimization passes on unstructured graph
    if (!profile.support_float64) {
        Shader::Optimization::LowerFp64ToFp32(program);
    }
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    if (info.sw_stage == SwStage::TessellationControl) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::HullShaderTransform(program, runtime_info);
    } else if (info.sw_stage == SwStage::TessellationEval) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::DomainShaderTransform(program, runtime_info);
    }
    Shader::Optimization::RingAccessElimination(program, runtime_info);
    Shader::Optimization::ReadLaneEliminationPass(program);
    Shader::IR::DumpProgram(program, info, "pre-res-discover.");
    auto resources = Shader::Optimization::ResourceDiscoverPass(program, profile);
    Shader::Optimization::FlattenExtendedUserdataPass(program);
    Shader::IR::DumpProgram(program, info, "pre-res-patch.");
    Shader::Optimization::ResourcePatchingPass(program.info, resources, profile);
    Shader::Optimization::LowerBufferFormatToRaw(program);
    Shader::Optimization::SharedMemorySimplifyPass(program, profile);
    Shader::Optimization::SharedMemoryToStoragePass(program, runtime_info, profile);
    Shader::Optimization::LowerUserClipPlanes(program, runtime_info);
    Shader::Optimization::PhiSimplificationPass(program);
    Shader::Optimization::InverseBallotEliminationPass(program);
    Shader::Optimization::LowerHardwareIntrinsics(program);
    Shader::IR::DumpProgram(program, info, "pre-lower-phi.");

    // Prepare for structurization by clearing flow graph and lowering phis
    for (auto* ir_block : program.blocks) {
        ir_block->imm_predecessors.clear();
        ir_block->imm_successors.clear();
        ir_block->ssa_state.Reset();
    }
    Shader::Optimization::LowerPhisToRegsPass(program);

    // Structurize control flow graph and create program.
    program.syntax_list = Shader::Gcn::BuildASL(pools, cfg, info);
    program.blocks = GenerateBlocks(program.syntax_list);
    program.post_order_blocks = Shader::IR::PostOrder(program.syntax_list.front().data.block);

    // Run optimization passes on structured graph
    Shader::Optimization::SsaRepairPass(program);
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::SharedMemoryBarrierPass(program, runtime_info, profile);
    Shader::Optimization::WaveMemoryBarrierPass(program, runtime_info, profile);
    Shader::Optimization::DeadCodeEliminationPass(program);
    Shader::Optimization::LowerCubeIntrinsics(program);
    Shader::Optimization::LowerWave64BallotPass(program, runtime_info, profile);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    Shader::Optimization::DeadCodeEliminationPass(program);
    if (info.sw_stage == SwStage::Fragment && profile.needs_integer_interpolation_fix) {
        Shader::Optimization::InterpolatedIntegerPass(program);
    }
    Shader::Optimization::CollectShaderInfoPass(program, profile);
    Shader::IR::DumpProgram(program, info);
    {
        static const bool dump_stats = [] {
            const char* env = std::getenv("BB_SHADER_STATS");
            return env && env[0] != '\0' && env[0] != '0';
        }();
        if (dump_stats) {
            u32 mul_leg = 0, mac_leg = 0, mad_leg = 0, min_leg = 0, max_leg = 0, med3 = 0;
            u32 s_bar = 0, g_rlane = 0, g_rflane = 0;
            for (const auto& ins : program.ins_list) {
                switch (ins.opcode) {
                case Gcn::Opcode::V_MUL_LEGACY_F32: ++mul_leg; break;
                case Gcn::Opcode::V_MAC_LEGACY_F32: ++mac_leg; break;
                case Gcn::Opcode::V_MAD_LEGACY_F32: ++mad_leg; break;
                case Gcn::Opcode::V_MIN_LEGACY_F32: ++min_leg; break;
                case Gcn::Opcode::V_MAX_LEGACY_F32: ++max_leg; break;
                case Gcn::Opcode::V_MED3_F32: ++med3; break;
                case Gcn::Opcode::S_BARRIER: ++s_bar; break;
                case Gcn::Opcode::V_READLANE_B32: ++g_rlane; break;
                case Gcn::Opcode::V_READFIRSTLANE_B32: ++g_rflane; break;
                default: break;
                }
            }
            u32 ir_tot = 0, ir_mul = 0, ir_fma = 0, ir_div = 0, ir_isnan = 0, ir_med3 = 0;
            u32 ir_sat = 0, ir_sel = 0, ir_bar = 0, ir_wbar = 0, ir_sld = 0, ir_sst = 0;
            u32 ir_rfl = 0, ir_rl = 0, ir_bal = 0, ir_fc = 0;
            for (const auto* blk : program.blocks) {
                for (const auto& inst : *blk) {
                    ++ir_tot;
                    switch (inst.GetOpcode()) {
                    case IR::Opcode::FPMul32: ++ir_mul; break;
                    case IR::Opcode::FPFma32: ++ir_fma; break;
                    case IR::Opcode::FPDiv32: ++ir_div; break;
                    case IR::Opcode::FPIsNan32: ++ir_isnan; break;
                    case IR::Opcode::FPMedTri32: ++ir_med3; break;
                    case IR::Opcode::FPSaturate32: ++ir_sat; break;
                    case IR::Opcode::SelectF32:
                    case IR::Opcode::SelectU32:
                    case IR::Opcode::SelectU1:
                    case IR::Opcode::SelectU64: ++ir_sel; break;
                    case IR::Opcode::Barrier: ++ir_bar; break;
                    case IR::Opcode::WorkgroupMemoryBarrier: ++ir_wbar; break;
                    case IR::Opcode::LoadSharedU16:
                    case IR::Opcode::LoadSharedU32:
                    case IR::Opcode::LoadSharedU64: ++ir_sld; break;
                    case IR::Opcode::WriteSharedU16:
                    case IR::Opcode::WriteSharedU32:
                    case IR::Opcode::WriteSharedU64: ++ir_sst; break;
                    case IR::Opcode::ReadFirstLane: ++ir_rfl; break;
                    case IR::Opcode::ReadLane: ++ir_rl; break;
                    case IR::Opcode::Ballot: ++ir_bal; break;
                    case IR::Opcode::GetAttribute:
                        if (inst.Arg(0).Attribute() == IR::Attribute::FragCoord) ++ir_fc;
                        break;
                    default: break;
                    }
                }
            }
            const bool is_cs = info.sw_stage == SwStage::Compute;
            const u32 lds_sz = is_cs ? runtime_info.hw.cs.shared_memory_size : 0u;
            const u32 wgx = is_cs ? runtime_info.hw.cs.workgroup_size[0] : 0u;
            const u32 wgy = is_cs ? runtime_info.hw.cs.workgroup_size[1] : 0u;
            const u32 wgz = is_cs ? runtime_info.hw.cs.workgroup_size[2] : 0u;
            char buf[512];
            std::snprintf(
                buf, sizeof(buf),
                "{\"kind\":\"ir\",\"hash\":\"%016llx\",\"stage\":%u,\"gcn\":%zu,"
                "\"mul_leg\":%u,\"mac_leg\":%u,\"mad_leg\":%u,\"min_leg\":%u,\"max_leg\":%u,"
                "\"med3\":%u,\"s_bar\":%u,\"g_rl\":%u,\"g_rfl\":%u,"
                "\"ir\":%u,\"ir_mul\":%u,\"ir_fma\":%u,\"ir_div\":%u,\"ir_isnan\":%u,"
                "\"ir_med3\":%u,\"ir_sat\":%u,\"ir_sel\":%u,\"ir_bar\":%u,\"ir_wbar\":%u,"
                "\"ir_sld\":%u,\"ir_sst\":%u,\"ir_rfl\":%u,\"ir_rl\":%u,\"ir_bal\":%u,"
                "\"ir_fc\":%u,\"lds\":%u,\"lds_scratch\":%u,\"wg\":[%u,%u,%u]}",
                static_cast<unsigned long long>(info.pgm_hash), static_cast<u32>(info.sw_stage),
                program.ins_list.size(), mul_leg, mac_leg, mad_leg, min_leg, max_leg, med3, s_bar,
                g_rlane, g_rflane, ir_tot, ir_mul, ir_fma, ir_div, ir_isnan, ir_med3, ir_sat,
                ir_sel, ir_bar, ir_wbar, ir_sld, ir_sst, ir_rfl, ir_rl, ir_bal, ir_fc,
                lds_sz, info.shared_memory_scratch_size, wgx, wgy, wgz);
            bb_shader_stats_write(buf);
        }
    }

    return program;
}

} // namespace Shader
