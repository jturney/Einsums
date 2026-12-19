//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/Options/Get.hpp>

#include <cstdint>

/*
 * The packed engine's options, declared where the engine reads them.
 */

EINSUMS_NAMESPACE_BEGIN(option)

/// Cap, in MiB, on the temporary buffers the multi-K flatten route allocates.
///
/// The route transposes whole operands (448 MiB on ccsd's `ab-cad-dcb`) into buffers that only grow.
/// A cap transposes a chunk of K at a time instead, costing 2-12% on that shape depending on the
/// cap and precision. Zero, the default, means no cap.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmFlattenBudget = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:flatten-budget", "Cap the multi-K flatten route's temporary buffers, in MiB (0 = transpose whole operands)",
    "PackedGemm", 0, "MIB", cl::RangeBetween<std::int64_t>(0, std::int64_t{1} << 20));

/// Run complex contractions on x86 through the rung's REAL tile kernel, by the 1m method.
///
/// Changes the engine, not which contractions reach the packed loops. SME always uses 1m; rungs
/// below x86-64-v2 and non-x86 rungs have no 1m route and ignore it.
inline constinit cl::ConfigOption<bool> PackedGemmComplex1m = cl::config_flag(
    "einsums:packed-gemm:complex-1m", "Run complex contractions on x86 through the real tile kernel (1m method)", "PackedGemm", false);

/// Physical cores the engine assumes share one L3, in place of the count read from sysfs.
///
/// Zero detects it (from sysfs on Linux, else 1). It sizes the per-L3 teams that share a packed B
/// panel, never the result. Tests pin it.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmCoresPerL3 =
    cl::config_opt<std::int64_t>("einsums:packed-gemm:cores-per-l3", "Physical cores sharing one L3 cache (0 = detect)", "PackedGemm", 0,
                                 "N", cl::RangeBetween<std::int64_t>(0, 4096));

/// Budget, in KiB, for the block-GEMM strategy's M by N temporary of C.
///
/// Zero derives it: four times the L1 (the M4 optimum), floored at 512 KiB (for Zen+'s 32 KiB L1).
/// Speed and memory only. For sweeps.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmCTempBudget = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:c-temp-budget", "Budget for the block-GEMM strategy's C temporary, in KiB (0 = derive from the L1)", "PackedGemm",
    0, "KIB", cl::RangeBetween<std::int64_t>(0, std::int64_t{1} << 30));

/// Output elements below which an outer product is left to the generic loop.
///
/// The packed passes cost a fixed setup that a small outer product does not repay. Where the
/// generic loop stops winning depends on the machine and moves whenever that loop does; the
/// default was measured on an Apple M4, and @c einsums-tune measures it on the machine at hand.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmOuterProductFloor =
    cl::config_opt<std::int64_t>("einsums:packed-gemm:outer-product-floor",
                                 "Output elements below which an outer product takes the generic loop rather than the packed passes",
                                 "PackedGemm", 768, "ELEMENTS", cl::RangeBetween<std::int64_t>(0, std::int64_t{1} << 40));

/// Output elements from which a contiguous outer product with a prefactor takes ger and a separate
/// scaling pass rather than a k=1 GEMM.
///
/// ger has no beta, so a prefactor costs a pass over C; the k=1 GEMM folds it in, and wins until
/// its blocking overhead outgrows that pass. Measured between 65k and 332k elements on an Apple M4.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmOuterGemmMax = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:outer-gemm-max", "Output elements from which an outer product with a prefactor takes ger instead of a k=1 GEMM",
    "PackedGemm", std::int64_t{1} << 17, "ELEMENTS", cl::RangeBetween<std::int64_t>(0, std::int64_t{1} << 40));

/// Elements of the supplying operand below which a GEMV-shaped contraction whose axes do not form a
/// matrix is not streamed: where the stream starts to beat the compiled generic loop.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmStreamMinElems = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:stream-min-elems", "Supplying-operand elements below which a GEMV-shaped or batch-dot contraction is not streamed",
    "PackedGemm", 4096, "ELEMENTS", cl::RangeBetween<std::int64_t>(0, std::int64_t{1} << 40));

/// Elements of the streamed operand each thread must have before the stream forks another.
///
/// Below it the region's fork and the per-thread buffers cost more than the elements they would
/// share. Measured on an Apple M4: 16384 forked too early and was slower at every mid size. A GEMV
/// the vendor cannot thread is streamed from two threads' worth.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmStreamElemsPerThread = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:stream-elems-per-thread", "Streamed-operand elements each thread must have before the stream forks another",
    "PackedGemm", 65536, "ELEMENTS", cl::RangeBetween<std::int64_t>(1, std::int64_t{1} << 40));

/// Columns up to which a GEMM with one small free extent runs the skinny kernel rather than a vendor
/// or packed GEMM.
///
/// The skinny kernel reads the large operand once with every column of C held in registers, so its
/// time is one read of that operand until the arithmetic catches up. With the large operand stored
/// with its free index contiguous it beat Accelerate at every width from 2 to 32 columns on an
/// Apple M4, at 4 threads and at 10.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmSkinnyMaxN = cl::config_opt<std::int64_t>(
    "einsums:packed-gemm:skinny-max-n", "Columns up to which a GEMM with one small free extent runs the skinny kernel", "PackedGemm", 32,
    "COLUMNS", cl::RangeBetween<std::int64_t>(0, 4096));

/// Columns per thread up to which a skinny GEMM whose large operand is contiguous along the summed
/// index runs the skinny kernel rather than the vendor's GEMM.
///
/// That layout turns compute-bound at fewer columns than the other, and a vendor GEMM with a matrix
/// unit then wins until enough cores share the arithmetic. On an Apple M4 the kernel won at up to 8
/// columns on 4 threads and lost at 16, and won at 32 on 10 threads.
inline constinit cl::ConfigOption<std::int64_t> PackedGemmSkinnyKColsPerThread =
    cl::config_opt<std::int64_t>("einsums:packed-gemm:skinny-k-cols-per-thread",
                                 "Columns per thread up to which a skinny GEMM contiguous along its summed index runs the skinny kernel",
                                 "PackedGemm", 3, "COLUMNS", cl::RangeBetween<std::int64_t>(0, 4096));

/// Print each packed contraction's resolved plan and blocking to stderr.
///
/// Group dims and strides, register and cache blocks, and the write-back taken. For diagnosis.
inline constinit cl::ConfigOption<bool> PackedGemmDumpPlan =
    cl::config_flag("einsums:packed-gemm:dump-plan", "Print each packed contraction's plan and blocking to stderr", "PackedGemm", false);

EINSUMS_NAMESPACE_END(option)

EINSUMS_NAMESPACE_BEGIN()

/**
 * @brief Give the packed engine's options their command-line presence. Idempotent.
 */
EINSUMS_EXPORT int register_Einsums_PackedGemm_options();

namespace detail {
[[maybe_unused]] static int const register_options_Einsums_PackedGemm = register_Einsums_PackedGemm_options();
}

EINSUMS_NAMESPACE_END()
