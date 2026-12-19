//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Per-rung skinny-GEMM kernel translation unit. NOT compiled directly: the thin wrappers
// stripes_add_dispatch_sources() generates (one per instruction-set rung) each define
// STRIPES_ARCH_NS and add that rung's flags, then include this file, so the kernels compile once per
// rung at that rung's vector width. SkinnyKernelDispatch.cpp picks the best rung at runtime.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/SkinnyKernel.hpp>

#define EINSUMS_SKINNY_KERNEL_NS STRIPES_ARCH_NS
#include <complex>
#include <cstdint>

// The sme rung's copy is compiled with +sme2+sme-f64f64 and adds the SME double kernel. Gate on
// __ARM_FEATURE_SME2 alone, as MicroKernelImpl.cpp does: clang defines no macro for sme-f64f64.
#if defined(__ARM_FEATURE_SME2)
#    define EINSUMS_SKINNY_HAVE_SME 1
#    include "SkinnySmeKernel.hpp"
#endif

#include "SkinnyKernelBody.hpp"

EINSUMS_NAMESPACE_BEGIN(packed_gemm)
namespace STRIPES_ARCH_NS {

#define EINSUMS_SKINNY_INSTANTIATE(T)                                                                                                      \
    template void    skinny_m_block<T>(T *, int64_t, int64_t, T const *, int64_t, T const *, int64_t, int64_t, int64_t, T);                \
    template void    skinny_k_block<T>(T *, int64_t, int64_t, T const *, int64_t, T const *, int64_t, int64_t, int64_t, T);                \
    template int64_t skinny_unit_rows<T>(bool, int64_t);

EINSUMS_SKINNY_INSTANTIATE(float)
EINSUMS_SKINNY_INSTANTIATE(double)
EINSUMS_SKINNY_INSTANTIATE(std::complex<float>)
EINSUMS_SKINNY_INSTANTIATE(std::complex<double>)

#undef EINSUMS_SKINNY_INSTANTIATE

} // namespace STRIPES_ARCH_NS
EINSUMS_NAMESPACE_END(packed_gemm)
