// bllm::rt tensor descriptions in the vendor's hbDNNTensorProperties form.
//
// Code written against libdnn reads shapes, strides and scales from that struct. This fills
// it from a bllm::rt::TensorInfo the way libdnn describes the same tensor, so such code can
// switch runtimes without rewriting its tensor handling. Header-only and needs only the
// vendor header for the struct layout: nothing here calls or links libdnn.
#pragma once

#include <hobot/dnn/hb_dnn.h>

#include <cstring>

#include "bllm/rt.h"

namespace bllm {
namespace rt {

inline int32_t dnnTensorType(DType t) {
  switch (t) {
    case DType::S8: return HB_DNN_TENSOR_TYPE_S8;
    case DType::U8: return HB_DNN_TENSOR_TYPE_U8;
    case DType::Bool: return HB_DNN_TENSOR_TYPE_BOOL8;
    case DType::S16: return HB_DNN_TENSOR_TYPE_S16;
    case DType::U16: return HB_DNN_TENSOR_TYPE_U16;
    case DType::F16: return HB_DNN_TENSOR_TYPE_F16;
    case DType::S32: return HB_DNN_TENSOR_TYPE_S32;
    case DType::U32: return HB_DNN_TENSOR_TYPE_U32;
    case DType::F32: return HB_DNN_TENSOR_TYPE_F32;
    case DType::S64: return HB_DNN_TENSOR_TYPE_S64;
    case DType::U64: return HB_DNN_TENSOR_TYPE_U64;
    case DType::F64: return HB_DNN_TENSOR_TYPE_F64;
    default: throw Error(std::string("no hbDNN tensor type for ") + dtypeName(t));
  }
}

/// Fill `p` from `t`. When `t` has scales, `p->scale` points into `t`, which must then
/// outlive `p`.
inline void fillDnnProperties(const TensorInfo& t, hbDNNTensorProperties* p) {
  std::memset(p, 0, sizeof *p);
  if (t.dims.size() > HB_DNN_TENSOR_MAX_DIMENSIONS) throw Error("tensor " + t.name + " has too many dimensions for hbDNN");
  p->validShape.numDimensions = (int32_t)t.dims.size();
  for (size_t k = 0; k < t.dims.size(); ++k) {
    p->validShape.dimensionSize[k] = (int32_t)t.dims[k];
    p->stride[k] = t.strides[k];
  }
  p->tensorType = dnnTensorType(t.dtype);
  p->alignedByteSize = (int64_t)t.buffer_size;
  if (t.scales.empty()) {
    p->quantiType = NONE;
  } else {
    p->quantiType = SCALE;
    p->quantizeAxis = t.quant_axis < 0 ? 0 : t.quant_axis;
    p->scale.scaleLen = (int32_t)t.scales.size();
    p->scale.scaleData = const_cast<float*>(t.scales.data());
    p->scale.zeroPointLen = (int32_t)t.zero_points.size();
    p->scale.zeroPointData = t.zero_points.empty() ? nullptr : const_cast<int32_t*>(t.zero_points.data());
  }
}

}  // namespace rt
}  // namespace bllm
