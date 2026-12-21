
#include "dxbc_converter.hpp"
#include "nt/dxbc_binding_map.hpp"
#include "shader_common.hpp"
#include "llvm/IR/Function.h"
#include <memory>

namespace dxmt::dxbc {

using namespace llvm::air;

class SM50BindingMap : public BindingMap {
public:
  llvm::Value *
  GetArgument(llvm::air::AIRBuilder &AIR, uint32_t TableIndex, uint32_t Index) {
    auto Fn = AIR.builder.GetInsertBlock()->getParent();
    auto Arg = Fn->getArg(TableIndex);
    auto TyArg = llvm::cast<llvm::PointerType>(Arg->getType())->getNonOpaquePointerElementType();
    auto TyStruct = llvm::cast<llvm::StructType>(TyArg);
    return AIR.builder.CreateLoad(TyStruct->getElementType(Index), AIR.builder.CreateStructGEP(TyStruct, Arg, Index));
  };

  virtual llvm::Optional<ConstantBufferDescriptor>
  GetConstantBuffer(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~ConstantBufferTableIndex == 0)
      return {};
    auto Iter = ConstantBuffers.find(Range);
    if (Iter == ConstantBuffers.end())
      return {};
    auto Pointer = GetArgument(Builder, ConstantBufferTableIndex, Iter->second.arg_index);
    return ConstantBufferDescriptor{Pointer, nullptr};
  }

  virtual llvm::Optional<SamplerDescriptor>
  GetSampler(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = Samplers.find(Range);
    if (Iter == Samplers.end())
      return {};
    auto Sampler = GetArgument(Builder, BindingTableIndex, Iter->second.arg_index);
    auto CubeSampler = GetArgument(Builder, BindingTableIndex, Iter->second.arg_cube_index);
    auto Metadata = GetArgument(Builder, BindingTableIndex, Iter->second.arg_metadata_index);
    return SamplerDescriptor{Sampler, CubeSampler, Metadata};
  }

  virtual llvm::Optional<TextureDescirptor>
  GetSRVTexture(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = SRVs.find(Range);
    if (Iter == SRVs.end())
      return {};
    if (Iter->second.resource_type == shader::common::ResourceType::NonApplicable)
      return {};
    auto Handle = GetArgument(Builder, BindingTableIndex, Iter->second.arg_index);
    auto Metadata = GetArgument(Builder, BindingTableIndex, Iter->second.arg_metadata_index);

    // assert(Iter->second.resource_type != shader::common::ResourceType::NonApplicable);
    auto ResourceKindLogical = air::to_air_resource_type(Iter->second.resource_type, Iter->second.compared);
    auto ResourceKind = air::lowering_texture_1d_to_2d(ResourceKindLogical);
    auto SampleType = std::visit(
        patterns{
            [](air::MSLInt) { return Texture::sample_int; }, [](air::MSLUint) { return Texture::sample_uint; },
            [](auto) { return Texture::sample_float; }
        },
        air::to_air_scaler_type(Iter->second.scaler_type)
    );
    auto MemoryAccess =
        Iter->second.sampled ? Texture::MemoryAccess::access_sample : Texture::MemoryAccess::access_read;

    return TextureDescirptor{Handle, Metadata, false, ResourceKind, ResourceKindLogical, MemoryAccess, SampleType};
  }

  virtual llvm::Optional<TextureDescirptor>
  GetUAVTexture(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = UAVs.find(Range);
    if (Iter == UAVs.end())
      return {};
    if (Iter->second.resource_type == shader::common::ResourceType::NonApplicable)
      return {};
    auto Handle = GetArgument(Builder, BindingTableIndex, Iter->second.arg_index);
    auto Metadata = GetArgument(Builder, BindingTableIndex, Iter->second.arg_metadata_index);

    // assert(Iter->second.resource_type != shader::common::ResourceType::NonApplicable);
    auto ResourceKindLogical = air::to_air_resource_type(Iter->second.resource_type);
    auto ResourceKind = air::lowering_texture_1d_to_2d(ResourceKindLogical);
    auto SampleType = std::visit(
        patterns{
            [](air::MSLInt) { return Texture::sample_int; }, [](air::MSLUint) { return Texture::sample_uint; },
            [](auto) { return Texture::sample_float; }
        },
        air::to_air_scaler_type(Iter->second.scaler_type)
    );
    auto MemoryAccess = Iter->second.written ? (Iter->second.read ? Texture::MemoryAccess::acesss_readwrite
                                                                  : Texture::MemoryAccess::access_write)
                                             : Texture::MemoryAccess::access_read;

    return TextureDescirptor{Handle,       Metadata,  Iter->second.global_coherent, ResourceKind, ResourceKindLogical,
                             MemoryAccess, SampleType};
  }

  virtual llvm::Optional<BufferDescriptor>
  GetSRVBuffer(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = SRVs.find(Range);
    if (Iter == SRVs.end())
      return {};
    if (Iter->second.resource_type != shader::common::ResourceType::NonApplicable)
      return {};
    auto Handle = GetArgument(Builder, BindingTableIndex, Iter->second.arg_index);
    auto Metadata = GetArgument(Builder, BindingTableIndex, Iter->second.arg_metadata_index);
    return BufferDescriptor{Handle, Metadata, Iter->second.structure_stride, false};
  }

  virtual llvm::Optional<BufferDescriptor>
  GetUAVBuffer(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = UAVs.find(Range);
    if (Iter == UAVs.end())
      return {};
    if (Iter->second.resource_type != shader::common::ResourceType::NonApplicable)
      return {};
    auto Handle = GetArgument(Builder, BindingTableIndex, Iter->second.arg_index);
    auto Metadata = GetArgument(Builder, BindingTableIndex, Iter->second.arg_metadata_index);
    return BufferDescriptor{Handle, Metadata, Iter->second.structure_stride, Iter->second.global_coherent};
  }
  virtual llvm::Optional<CounterDescriptor>
  GetUAVCounter(llvm::air::AIRBuilder &Builder, RangeId Range, llvm::Value *Index) {
    if (~BindingTableIndex == 0)
      return {};
    auto Iter = UAVs.find(Range);
    if (Iter == UAVs.end())
      return {};
    if (Iter->second.resource_type != shader::common::ResourceType::NonApplicable)
      return {};
    auto Handle = GetArgument(Builder, BindingTableIndex, Iter->second.arg_counter_index);
    return CounterDescriptor{Handle};
  }

  uint32_t ConstantBufferTableIndex = ~0u;
  uint32_t BindingTableIndex = ~0u;

  std::map<RangeId, ConstantBufferInfo> ConstantBuffers;
  std::map<RangeId, SamplerInfo> Samplers;
  std::map<RangeId, ShaderResourceViewInfo> SRVs;
  std::map<RangeId, UnorderedAccessViewInfo> UAVs;
};

uint32_t
fove_define_map_argument(air::FunctionSignatureBuilder &func_signature, uint32_t index, const char *name, bool table) {
  return func_signature.DefineInput(air::ArgumentBindingBuffer{
      .buffer_size = {},
      .location_index = index,
      .array_size = 1,
      .memory_access = air::MemoryAccess::read,
      .address_space = table ? air::AddressSpace::device : air::AddressSpace::constant,
      .type = air::msl_uint,
      .arg_name = name,
  });
}

/* one axis of a SM50_FOVE_TABLE_* lookup: table[off + i] .. table[off + i + 1] linearly, i = floor(clamp(x, 0, n)) */
static llvm::Value *
fove_table_axis(llvm::IRBuilderBase &ir, llvm::Value *table, llvm::Value *x, llvm::Value *n, llvm::Value *off) {
  auto F32 = ir.getFloatTy();
  auto n1 = ir.CreateSelect(ir.CreateICmpEQ(n, ir.getInt32(0)), ir.getInt32(1), n);
  auto nf = ir.CreateUIToFP(n1, F32);
  auto xc = ir.CreateSelect(ir.CreateFCmpOLT(x, llvm::ConstantFP::get(F32, 0.0)), llvm::ConstantFP::get(F32, 0.0), x);
  xc = ir.CreateSelect(ir.CreateFCmpOGT(xc, nf), nf, xc);
  auto i = ir.CreateFPToUI(xc, ir.getInt32Ty());
  auto last = ir.CreateSub(n1, ir.getInt32(1));
  i = ir.CreateSelect(ir.CreateICmpUGT(i, last), last, i);
  auto f = ir.CreateFSub(xc, ir.CreateUIToFP(i, F32));
  auto idx = ir.CreateAdd(off, i);
  auto pa = ir.CreateGEP(F32, table, idx);
  auto pb = ir.CreateGEP(F32, table, ir.CreateAdd(idx, ir.getInt32(1)));
  auto a = ir.CreateLoad(F32, pa);
  auto b = ir.CreateLoad(F32, pb);
  return ir.CreateFAdd(a, ir.CreateFMul(ir.CreateFSub(b, a), f));
}

llvm::Value *
fove_map_coordinates(
    llvm::IRBuilderBase &builder, llvm::Module &module, llvm::Value *map, llvm::Value *coord, bool to_physical,
    bool table
) {
  auto &Context = module.getContext();
  if (table) {
    auto &ir = builder;
    auto I32 = ir.getInt32Ty();
    auto F32 = ir.getFloatTy();
    auto hdr = ir.CreatePointerCast(map, I32->getPointerTo(1));
    auto tab = ir.CreatePointerCast(map, F32->getPointerTo(1));
    auto W = ir.CreateLoad(I32, ir.CreateGEP(I32, hdr, ir.getInt32(0)));
    auto H = ir.CreateLoad(I32, ir.CreateGEP(I32, hdr, ir.getInt32(1)));
    auto PW = ir.CreateLoad(I32, ir.CreateGEP(I32, hdr, ir.getInt32(2)));
    auto PH = ir.CreateLoad(I32, ir.CreateGEP(I32, hdr, ir.getInt32(3)));
    auto off_sx = ir.getInt32(SM50_FOVE_TABLE_HEADER);
    auto off_sy = ir.CreateAdd(off_sx, ir.CreateAdd(W, ir.getInt32(1)));
    auto off_px = ir.CreateAdd(off_sy, ir.CreateAdd(H, ir.getInt32(1)));
    auto off_py = ir.CreateAdd(off_px, ir.CreateAdd(PW, ir.getInt32(1)));
    auto x = ir.CreateExtractElement(coord, (uint64_t)0);
    auto y = ir.CreateExtractElement(coord, (uint64_t)1);
    llvm::Value *rx, *ry;
    if (to_physical) {
      rx = fove_table_axis(ir, tab, x, W, off_sx);
      ry = fove_table_axis(ir, tab, y, H, off_sy);
    } else {
      rx = fove_table_axis(ir, tab, x, PW, off_px);
      ry = fove_table_axis(ir, tab, y, PH, off_py);
    }
    llvm::Value *r = llvm::UndefValue::get(coord->getType());
    r = ir.CreateInsertElement(r, rx, (uint64_t)0);
    r = ir.CreateInsertElement(r, ry, (uint64_t)1);
    return ir.CreateSelect(ir.CreateICmpEQ(W, ir.getInt32(0)), coord, r);
  }
  auto TyMap = llvm::Type::getInt8PtrTy(Context, 2);
  auto TyCoord = llvm::FixedVectorType::get(llvm::Type::getFloatTy(Context), 2);
  auto Attrs = llvm::AttributeList::get(
      Context,
      {
          {2U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::NoCapture)},
          {2U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::ReadOnly)},
          {~0U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::ArgMemOnly)},
          {~0U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::NoUnwind)},
          {~0U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::ReadOnly)},
          {~0U, llvm::Attribute::get(Context, llvm::Attribute::AttrKind::WillReturn)},
      }
  );
  auto Fn = module.getOrInsertFunction(
      to_physical ? "air.map_screen_to_physical_coordinates.v2f32.p2i8.i32"
                  : "air.map_physical_to_screen_coordinates.v2f32.p2i8.i32",
      llvm::FunctionType::get(TyCoord, {TyCoord, TyMap, builder.getInt32Ty()}, false), Attrs
  );
  return builder.CreateCall(Fn, {coord, builder.CreatePointerCast(map, TyMap), builder.getInt32(0)});
}

std::unique_ptr<BindingMap>
setup_binding_table2(
    const ShaderInfo *shader_info, air::FunctionSignatureBuilder &func_signature, llvm::Module &module,
    uint32_t argbuffer_constant_slot, uint32_t argbuffer_slot
) {
  auto binding_map = std::make_unique<SM50BindingMap>();

  if (!shader_info->binding_table.Empty()) {
    auto [type, metadata] = shader_info->binding_table.Build(module.getContext(), module.getDataLayout());
    std::string arg_name = "binding_table";
    if (argbuffer_slot != SM50_BINDING_INDEX_ARGUMENT_TABLE)
      arg_name += std::to_string(argbuffer_slot);
    binding_map->BindingTableIndex = func_signature.DefineInput(air::ArgumentBindingIndirectBuffer{
        .location_index = argbuffer_slot,
        .array_size = 1,
        .memory_access = air::MemoryAccess::read,
        .address_space = air::AddressSpace::constant,
        .struct_type = type,
        .struct_type_info = metadata,
        .arg_name = arg_name,
    });
  }
  if (!shader_info->binding_table_cbuffer.Empty()) {
    auto [type, metadata] = shader_info->binding_table_cbuffer.Build(module.getContext(), module.getDataLayout());
    std::string arg_name = "cbuffer_table";
    if (argbuffer_constant_slot != SM50_BINDING_INDEX_CONSTANT_BUFFER)
      arg_name += std::to_string(argbuffer_constant_slot);
    binding_map->ConstantBufferTableIndex = func_signature.DefineInput(air::ArgumentBindingIndirectBuffer{
        .location_index = argbuffer_constant_slot,
        .array_size = 1,
        .memory_access = air::MemoryAccess::read,
        .address_space = air::AddressSpace::constant,
        .struct_type = type,
        .struct_type_info = metadata,
        .arg_name = arg_name,
    });
  }

  binding_map->ConstantBuffers = shader_info->cbufferMap;
  binding_map->Samplers = shader_info->samplerMap;
  binding_map->SRVs = shader_info->srvMap;
  binding_map->UAVs = shader_info->uavMap;

  return binding_map;
};

} // namespace dxmt::dxbc