//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The one place the skinny kernels' rung is chosen. Compiled once, without arch flags; picks the
// best built rung, cached per element type.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/SkinnyKernel.hpp>

#include <Stripes/RungLadder.hpp>
#include <Stripes/RuntimeFeatures.hpp>
#include <complex>
#include <cstdint>

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

#define EINSUMS_SKINNY_DECLARE_RUNG_ENTRY(ns)                                                                                              \
    namespace ns {                                                                                                                         \
    template <typename T>                                                                                                                  \
    void skinny_m_block(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta);  \
    template <typename T>                                                                                                                  \
    void skinny_k_block(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta);  \
    template <typename T>                                                                                                                  \
    int64_t skinny_unit_rows(bool m_contig, int64_t k);                                                                                    \
    }

STRIPES_FOR_EACH_BUILT_RUNG(EINSUMS_SKINNY_DECLARE_RUNG_ENTRY)

#undef EINSUMS_SKINNY_DECLARE_RUNG_ENTRY

#define EINSUMS_SKINNY_DEFINE_ENTRY(T)                                                                                                     \
    template <>                                                                                                                            \
    EINSUMS_EXPORT SkinnyBlockFn<T> skinny_m_block_entry<T>() {                                                                            \
        static SkinnyBlockFn<T> const fn = stripes::select<SkinnyBlockFn<T>>(STRIPES_LADDER(skinny_m_block<T>));                           \
        return fn;                                                                                                                         \
    }                                                                                                                                      \
    template <>                                                                                                                            \
    EINSUMS_EXPORT SkinnyBlockFn<T> skinny_k_block_entry<T>() {                                                                            \
        static SkinnyBlockFn<T> const fn = stripes::select<SkinnyBlockFn<T>>(STRIPES_LADDER(skinny_k_block<T>));                           \
        return fn;                                                                                                                         \
    }                                                                                                                                      \
    template <>                                                                                                                            \
    EINSUMS_EXPORT SkinnyRowsFn skinny_unit_rows_entry<T>() {                                                                              \
        static SkinnyRowsFn const fn = stripes::select<SkinnyRowsFn>(STRIPES_LADDER(skinny_unit_rows<T>));                                 \
        return fn;                                                                                                                         \
    }

EINSUMS_SKINNY_DEFINE_ENTRY(float)
EINSUMS_SKINNY_DEFINE_ENTRY(double)
EINSUMS_SKINNY_DEFINE_ENTRY(std::complex<float>)
EINSUMS_SKINNY_DEFINE_ENTRY(std::complex<double>)

#undef EINSUMS_SKINNY_DEFINE_ENTRY

EINSUMS_NAMESPACE_END(packed_gemm)
