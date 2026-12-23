..
    Copyright (c) The Einsums Developers. All rights reserved.
    Licensed under the MIT License. See LICENSE.txt in the project root for license information.

=============
GEMM Batching
=============

The ``GEMMBatching`` optimization pass collapses groups of independent
GEMM-pattern einsum nodes into a single ``blas::gemm_batch`` call. The
primary win is OpenMP-parallel execution across the batch dimension: many
small independent matrix multiplies can now run in parallel instead of
one-by-one.

.. note::

   Einsums's current ``blas::gemm_batch`` is an OpenMP-parallel loop
   over per-matrix vendor GEMM calls, or over an inline small-GEMM kernel
   when every dimension is below a cutoff that rises with the thread count
   (``libs/Einsums/BLASVendor/src/gemm_batch.cpp``).
   It is not a vendor-native batched GEMM such as MKL's
   ``cblas_dgemm_batch`` or OpenBLAS's batched path. If Einsums ever
   gains a vendor-native override, this pass benefits automatically
   with no code change on the pass side.

   The speedup therefore comes from batch-level parallelism, not
   from vendor-level dispatch amortization. The win is largest when
   each individual GEMM is small enough that its own internal BLAS
   threads do not already saturate the machine: attention heads,
   Kronecker factors, per-sample evaluations, and batched chemistry
   fragments. For large matrices where each GEMM already occupies all
   cores, batching can be neutral or slightly negative.

The pass runs automatically as part of ``PassManager::create_default()``.
If you already use the default pipeline, no code changes are needed.

.. contents::
   :local:

When batching kicks in
======================

The pass only considers einsums that match the "GEMM shape":

- Rank-2 × rank-2 → rank-2 contraction.
- Exactly one link (contracted) index.

At capture time, a ``GemmHint`` is attached to matching einsums'
descriptors; einsums that don't match (any rank-3+, multi-link, or
reduction patterns) get no hint and are ignored by the pass.

For a group of matching einsums to batch together, every member must
agree on:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Notes
   * - Dependency level
     - Two einsums at different topological levels have a data
       dependency between them; can't execute in parallel, can't batch.
   * - ``m``, ``n``, ``k``
     - All three GEMM dimensions must match exactly.
   * - ``trans_a``, ``trans_b``
     - Derived from the index pattern. ``ik;kj->ij`` is ``NN``;
       ``ki;kj->ij`` is ``TN``; etc.
   * - Storage order of A, B and C
     - Row- and column-major operands both batch, and one product may mix
       them, but every member must mix them the same way. See
       `Storage order`_.
   * - Element type
     - All members must share one of: ``float``, ``double``,
       ``std::complex<float>``, ``std::complex<double>``.
   * - ``alpha``, ``beta`` (bit-equal)
     - Compared at the bit level, real and imaginary parts both, not
       numerically. 1.0 and 0.9999... never batch together even though
       they look "close".
   * - ``lda``, ``ldb``, ``ldc``
     - ``blas::gemm_batch`` takes one leading-dim triple for the whole
       batch. Members with mismatched strides (e.g. a view vs an
       owning tensor) are rejected as a group.

Any mismatch in the key splits the group. A workload can produce
multiple batches if, say, half the einsums are ``float`` and half are
``double``, in which case the pass emits one ``BatchedGemm`` per compatible
group.

A compatible group is still left alone when:

- **Each GEMM is too large to gain.** With the cost model the default
  pipeline supplies, a group whose single GEMM is estimated above
  ``max_gemm_us`` (default 100 us) stays as independent nodes, which a
  parallel executor spreads across workers. These count toward
  ``num_gate_skipped()``.
- **Another node interferes.** A node between the first and last member
  that reads or writes one of the group's operands, or any control-flow
  node there, rejects the group.

Conjugated einsums, einsums carrying a permutation operator, and nodes
with a feature the pass does not understand are never candidates.

Storage order
=============

``blas::gemm_batch`` is column-major. To it a row-major matrix is its
transpose, so a product over row-major operands is still one call and
nothing is copied: the executor flips the transpose flag of an operand
stored in the other order than the destination, and for a row-major
destination it exchanges A and B, computing :math:`C^T = B^T A^T`. The
descriptor keeps ``m``, ``n``, ``k`` and the flags of the product as you
wrote it.

``cg::batched_gemm``, ``cg::grouped_batched_gemm`` and their blocked forms
take row-major operands the same way. The uniform forms want one storage
order per operand across the batch. The grouped forms put members of
different storage orders in different groups of one call. An offset given to
a blocked form counts elements of the base whatever its storage order.

Storage orders and leading dimensions are read from the live tensors at
every execution, so a ``rebind`` may change them. A ``BatchedGemm`` node
needs every member to change alike, and executing it throws
``std::invalid_argument``, naming the member, when they no longer agree.
Rebind before the passes run if members are going to differ. A
``GroupedBatchedGemm`` node has no such condition.

What the graph looks like
=========================

Before the pass:

.. code-block:: cpp

   cg::Graph graph("many_gemms");
   {
       cg::CaptureGuard guard(graph);
       for (int i = 0; i < 32; ++i)
           cg::einsum("ik;kj->ij", &Cs[i], As[i], Bs[i]);
   }
   // graph.num_nodes() == 32

After ``GEMMBatching`` (which ``create_default()`` runs for you):

.. code-block:: text

   graph.num_nodes() == 1

The single node has ``kind == OpKind::BatchedGemm``, 2*32 = 64 inputs
(A_0, B_0, A_1, B_1, …) and 32 outputs, and stores a
``BatchedGemmDescriptor`` recording the shared ``m/n/k/lda/ldb/ldc``
plus the ``batch_count`` and scalar-type tag.

The executor packs the data pointers from each tensor slot on every
call (so ``graph.rebind()`` continues to work) and then dispatches
``blas::gemm_batch<T>`` once per ``graph.execute()``.

End-to-end example
==================

A runnable example lives at
``libs/Einsums/ComputeGraph/examples/GEMMBatchingDemo.cpp``. Its core is:

.. code-block:: cpp

   namespace cg = einsums::compute_graph;

   constexpr int BATCH = 32;
   constexpr int M = 16, K = 16, N = 16;

   std::vector<Tensor<double, 2>> As, Bs, Cs;
   for (int i = 0; i < BATCH; ++i) {
       As.push_back(create_random_tensor<double>(fmt::format("A{}", i), M, K));
       Bs.push_back(create_random_tensor<double>(fmt::format("B{}", i), K, N));
       Cs.push_back(create_zero_tensor<double>(fmt::format("C{}", i), M, N));
   }

   cg::Graph graph("batched_workload");
   {
       cg::CaptureGuard guard(graph);
       for (int i = 0; i < BATCH; ++i)
           cg::einsum("ik;kj->ij", &Cs[i], As[i], Bs[i]);
   }

   auto pm = cg::PassManager::create_default();
   graph.apply(pm);         // GEMMBatching collapses the 32 nodes into 1
   graph.execute();

The demo times 32 GEMMs of shape 16×16×16 in double precision both ways and
prints the ratio. The result depends on the machine and its BLAS: on a 10-core
Apple Silicon box the batched node has measured slower than the 32 separate
nodes (about 0.4x to 0.7x), so run it on your own hardware before relying on
the batch for speed.

When batching does not help, or actively hurts
================================================

- **Large matrices**, say 256×256×256 or larger. BLAS dispatch overhead is a
  small fraction of the compute cost, so batching will not help much; in the
  default pipeline the profitability gate leaves such groups unbatched.
- **Very small batches** of 2 to 3 members. The setup cost of packing
  pointer arrays can outweigh the saved dispatch.
- **GPU paths.** The pass currently lives before GPU placement. GPU
  batching through ``cublasDgemmBatched`` or ``cublasDgemmStridedBatched`` is
  a future addition. For now, GPU-placed einsums are not batched.
- **Distributed tensors.** ``DistributionPlanning`` runs after
  ``GEMMBatching``. Einsums that would need distributed dispatch are
  not given a ``GemmHint`` by the capture path when that case is
  relevant, and even when they are, ``DistributionPlanning`` inspects
  ``EinsumDescriptor``, which ``BatchedGemm`` replaces. For now, treat the
  interaction with distributed dispatch as use one or the other, and do
  not expect both.

Opting out
==========

If you need to disable batching (e.g. for performance A/B testing), you
can build the pipeline manually and omit it:

.. code-block:: cpp

   cg::PassManager pm;
   pm.add<cg::passes::ConstantFolding>();
   pm.add<cg::passes::ScaleAbsorption>();
   pm.add<cg::passes::PermuteFusion>();
   pm.add<cg::passes::CSE>();
   pm.add<cg::passes::DeadNodeElimination>();
   // ... all other default passes except GEMMBatching
   graph.apply(pm);

Or apply ``GEMMBatching`` explicitly and inspect what it did:

.. code-block:: cpp

   auto [modified, pass] = graph.apply<cg::passes::GEMMBatching>();
   std::cout << "created " << pass.num_batches() << " batches, "
             << "absorbed " << pass.total_batched() << " einsums\n";

Implementation notes
====================

- ``GemmHint`` is plain data: each operand records its tensor id, its
  capture-time storage order and its capture-time leading dimension. The
  pass groups on those records, since nothing has executed yet. The batched
  executor resolves every member through the graph's slots on each call and
  re-derives storage orders and ``lda``/``ldb``/``ldc`` from the live
  tensors, so ``rebind`` and ``redirect_slot`` are honored.
- Complex alpha/beta are carried in full, imaginary part included.
- The pass only batches entries it can prove are safe. When any safety
  check (uniform strides, matching keys, no data dependencies) fails,
  the group is left unchanged and execution falls back to the usual
  per-einsum path. Correctness is preserved in every case.

TODO / future work
==================

- **MPS batched-matmul backend**: currently the MPS branch of
  ``gpu::blas::gemm_strided_batched`` falls through to the CPU
  pointer-array ``gemm_batch`` (the OpenMP-parallel loop). Apple's
  Metal Performance Shaders offers real GPU-accelerated batched
  matmul via ``MPSMatrixMultiplication`` (``batchStart`` /
  ``batchSize``) or ``MPSNDArrayMatrixMultiplication`` (macOS 13+).
  Wiring either into the MPS branch would give Apple Silicon users
  the same benefit CUDA users get from the vendor strided-batched
  primitive. Caveats: MPS's double-precision is weak (may still
  round-trip to CPU inside Metal), and ``MPSMatrix`` expects
  row-major storage, so the col-major-batch-last layout path needs
  attention.
- **Pointer-array GPU batching**: the GPU path handles strided
  batches today (an einsum that is a strided batch of matrix products, and
  ``cg::batched_gemm`` in strided form). The pass-driven pointer-
  array batches (from ``GEMMBatching`` over N independent 2D
  einsums) stay on CPU. Extending to GPU needs either
  ``cublasDgemmBatched`` (the pointer-array variant) or per-slice
  D2H staging onto a contiguous device buffer first.
- **Partial-contraction fast paths**: multi-link cases like
  ``"bijk;bjkl->bil"`` can sometimes be flattened to GEMM when the
  multiple link indices are memory-adjacent. Not detected today.

See also
========

- :doc:`optimization_passes`: catalog of every pass in the default pipeline.
- :doc:`operations`: ``cg::einsum`` string syntax reference.
- ``libs/Einsums/ComputeGraph/tests/unit/GEMMBatching.cpp``:
  correctness suite exercising all skip paths plus multi-type and
  multi-batch cases.
- ``libs/Einsums/ComputeGraph/tests/unit/RowMajorBatchedGemm.cpp``:
  every mix of storage orders, and rebinds that change one.
- ``libs/Einsums/ComputeGraph/tests/unit/StridedBatchedGemm.cpp``:
  3D, 4D, and 5D batched contractions taking the strided-batch route of an
  einsum node, their correctness and save/load, plus the Target::GPU routing
  test.
