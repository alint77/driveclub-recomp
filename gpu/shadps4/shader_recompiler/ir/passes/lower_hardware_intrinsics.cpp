// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {

static void LowerCmpClass(IR::Block& block, IR::Inst& inst) {
    ASSERT_MSG(inst.Arg(1).IsImmediate(), "Unable to resolve compare operation");
    const auto class_mask = static_cast<IR::FloatClassFunc>(inst.Arg(1).U32());
    if ((class_mask & IR::FloatClassFunc::NaN) == IR::FloatClassFunc::NaN) {
        inst.ReplaceOpcode(IR::Opcode::FPIsNan32);
    } else if ((class_mask & IR::FloatClassFunc::Infinity) == IR::FloatClassFunc::Infinity) {
        inst.ReplaceOpcode(IR::Opcode::FPIsInf32);
    } else if ((class_mask & IR::FloatClassFunc::Finite) == IR::FloatClassFunc::Finite) {
        IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
        const IR::F32 value = IR::F32{inst.Arg(0)};
        inst.ReplaceUsesWithAndRemove(
            ir.LogicalNot(ir.LogicalOr(ir.FPIsNan(value), ir.FPIsInf(value))));
    } else {
        UNREACHABLE();
    }
}

static void LowerPackedAncillary(IR::Block& block, IR::Inst& inst) {
    if (inst.Arg(0).IsImmediate() || !inst.Arg(1).IsImmediate() || !inst.Arg(2).IsImmediate()) {
        return;
    }
    IR::Inst* value = inst.Arg(0).Inst();
    if (value->GetOpcode() != IR::Opcode::GetAttributeU32 ||
        value->Arg(0).Attribute() != IR::Attribute::PackedAncillary) {
        return;
    }
    const u32 offset = inst.Arg(1).U32();
    const u32 bits = inst.Arg(2).U32();
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    if (offset >= 8 && offset + bits <= 12) {
        const auto sample_index = ir.GetAttributeU32(IR::Attribute::SampleIndex);
        if (offset == 8 && bits == 4) {
            inst.ReplaceUsesWithAndRemove(sample_index);
        } else {
            inst.ReplaceUsesWithAndRemove(
                ir.BitFieldExtract(sample_index, ir.Imm32(offset - 8), ir.Imm32(bits)));
        }
    } else if (offset >= 16 && offset + bits <= 27) {
        const auto mrt_index = ir.GetAttributeU32(IR::Attribute::RenderTargetIndex);
        if (offset == 16 && bits == 11) {
            inst.ReplaceUsesWithAndRemove(mrt_index);
        } else {
            inst.ReplaceUsesWithAndRemove(
                ir.BitFieldExtract(mrt_index, ir.Imm32(offset - 16), ir.Imm32(bits)));
        }
    } else {
        UNREACHABLE_MSG("Unhandled bitfield extract from ancillary VGPR offset={}, bits={}", offset,
                        bits);
    }
    value->ReplaceUsesWithAndRemove(ir.Imm32(0U));
}

static void LowerMaskedBitCount(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::U32 thread_mask{
        ir.GetAttributeU32(IR::Attribute::SubgroupLtMask, inst.Arg(2).U1() ? 1 : 0)};
    const IR::U32 masked_value{ir.BitCount(ir.BitwiseAnd(IR::U32{inst.Arg(0)}, thread_mask))};
    inst.ReplaceUsesWithAndRemove(ir.IAdd(masked_value, IR::U32{inst.Arg(1)}));
}

static void Lower(IR::Block& block, IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::FPCmpClass32:
        return LowerCmpClass(block, inst);
    case IR::Opcode::BitFieldUExtract:
        return LowerPackedAncillary(block, inst);
    case IR::Opcode::MaskedBitCount32:
        return LowerMaskedBitCount(block, inst);
    default:
        break;
    }
}

void LowerHardwareIntrinsics(IR::Program& program) {
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            Lower(*block, inst);
        }
    }
}

static IR::F32 SelectCubeResult(IR::IREmitter& ir, const IR::F32& x, const IR::F32& y,
                                const IR::F32& z, const IR::F32& x_res, const IR::F32& y_res,
                                const IR::F32& z_res) {
    const IR::F32 abs_x{ir.FPAbs(x)};
    const IR::F32 abs_y{ir.FPAbs(y)};
    const IR::F32 abs_z{ir.FPAbs(z)};
    const IR::U1 z_face_cond{
        ir.LogicalAnd(ir.FPGreaterThanEqual(abs_z, abs_x), ir.FPGreaterThanEqual(abs_z, abs_y))};
    const IR::U1 y_face_cond{ir.FPGreaterThanEqual(abs_y, abs_x)};
    return IR::F32{ir.Select(z_face_cond, z_res, ir.Select(y_face_cond, y_res, x_res))};
}

void LowerCubeIntrinsics(IR::Program& program) {
    for (IR::Block* const block : program.blocks) {
        for (auto it = block->begin(); it != block->end();) {
            IR::Inst& inst = *it++;
            const IR::Opcode op = inst.GetOpcode();
            if (op != IR::Opcode::CubeFaceId && op != IR::Opcode::CubeFaceSc &&
                op != IR::Opcode::CubeFaceTc && op != IR::Opcode::CubeFaceMa) {
                continue;
            }
            if (!inst.HasUses()) {
                inst.Invalidate();
                block->Instructions().erase(IR::Block::InstructionList::s_iterator_to(inst));
                continue;
            }
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::F32 x{inst.Arg(0)};
            const IR::F32 y{inst.Arg(1)};
            const IR::F32 z{inst.Arg(2)};
            IR::F32 result{};
            if (op == IR::Opcode::CubeFaceId) {
                const IR::F32 x_face{ir.Select(ir.FPLessThan(x, ir.Imm32(0.f)), ir.Imm32(1.f), ir.Imm32(0.f))};
                const IR::F32 y_face{ir.Select(ir.FPLessThan(y, ir.Imm32(0.f)), ir.Imm32(3.f), ir.Imm32(2.f))};
                const IR::F32 z_face{ir.Select(ir.FPLessThan(z, ir.Imm32(0.f)), ir.Imm32(5.f), ir.Imm32(4.f))};
                result = SelectCubeResult(ir, x, y, z, x_face, y_face, z_face);
            } else if (op == IR::Opcode::CubeFaceSc) {
                const IR::F32 x_sc{ir.Select(ir.FPLessThan(x, ir.Imm32(0.f)), z, ir.FPNeg(z))};
                const IR::F32 y_sc{x};
                const IR::F32 z_sc{ir.Select(ir.FPLessThan(z, ir.Imm32(0.f)), ir.FPNeg(x), x)};
                result = SelectCubeResult(ir, x, y, z, x_sc, y_sc, z_sc);
            } else if (op == IR::Opcode::CubeFaceTc) {
                const IR::F32 x_z_tc{ir.FPNeg(y)};
                const IR::F32 y_tc{ir.Select(ir.FPLessThan(y, ir.Imm32(0.f)), ir.FPNeg(z), z)};
                result = SelectCubeResult(ir, x, y, z, x_z_tc, y_tc, x_z_tc);
            } else {
                const IR::F32 two{ir.Imm32(2.f)};
                result = SelectCubeResult(ir, x, y, z, ir.FPMul(x, two), ir.FPMul(y, two),
                                          ir.FPMul(z, two));
            }
            inst.ReplaceUsesWithAndRemove(result);
        }
    }
}

} // namespace Shader::Optimization
