//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/BufferAllocator/BufferAllocator.hpp>
#include <Einsums/Concepts/File.hpp>
#include <Einsums/Concepts/SubscriptChooser.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/GPU/DeviceVector.hpp>
#include <Einsums/GPU/Runtime.hpp>
#include <Einsums/Python/Protocol.hpp>
#include <Einsums/Tensor/PendingInit.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TensorForward.hpp>
#include <Einsums/TensorBase/IndexUtilities.hpp>
#include <Einsums/TensorBase/Options.hpp>
#include <Einsums/TensorBase/TensorBase.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/TensorImpl/TensorImplOperations.hpp>

#include <fmt/format.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN()

namespace detail {
/**
 * @brief Returns @p tensor, after checking that it has storage a view can point into.
 *
 * A view copies its parent's data pointer when it is made. A deferred tensor has
 * none yet, so a view of it would keep that missing pointer after the tensor is
 * materialized, and reading it faults. A view taken inside a capture (``cg::view``,
 * or a Python slice, which routes there) is recorded as a View node that the graph
 * builds against the live storage, so that is the way to view a tensor the graph has
 * not allocated yet.
 *
 * @param tensor The tensor to view.
 * @param what What is being taken, for the message.
 * @throws std::logic_error when @p tensor is deferred.
 */
template <typename Tensor>
Tensor &viewable(Tensor &tensor, char const *what) {
    if (!tensor.is_materialized()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "{}: tensor '{}' has no storage yet (it is deferred), and a view of it would keep a pointer that "
                                "materializing the tensor never updates. Take the view inside the capture (cg::view, or a Python "
                                "slice, which routes there), where the graph records it against the live storage, or materialize "
                                "the tensor first.",
                                what, tensor.name());
    }
    return tensor;
}

/**
 * @brief Throws when @p tensor is a graph's intermediate and that graph is not replaying.
 *
 * An intermediate is the graph's to free, reuse or hold a tile at a time, so outside a replay
 * what it holds depends on its size, the machine and the pipeline, and a write to it is lost or
 * overwritten. Any tensor type sharing a storage block works, so a view of an intermediate is
 * refused along with it.
 *
 * @param tensor The tensor to use.
 * @param what What is being done, for the message.
 * @throws std::logic_error when @p tensor is an intermediate and no replay of its graph is running.
 */
template <typename Tensor>
void refuse_if_scratch(Tensor const &tensor, char const *what) {
    auto const &storage = tensor.storage();
    if (storage == nullptr || storage->scratch == nullptr || storage->scratch->readable()) [[likely]] {
        return;
    }
    EINSUMS_THROW_EXCEPTION(std::logic_error,
                            "{}: tensor '{}' is an intermediate of graph '{}', which keeps its values only while it replays: "
                            "a pass may free it, reuse its memory, or hold it a tile at a time. Declare it with "
                            "intermediate=False to use it after execute().",
                            what, tensor.name(), storage->scratch->graph);
}

/**
 * @brief Returns @p tensor, after checking that it has storage to read or write through.
 *
 * A tensor a graph declared has no storage until the graph materializes it, and an intermediate
 * the graph owns loses it again after its last use in a replay. Its data pointer is then null or a
 * sentinel: an element read through it faults, and a buffer exported from it is a null pointer
 * with a full length, which numpy silently replaces with a new uninitialized array.
 *
 * An intermediate is refused outside a replay even when it has storage: what it holds then is
 * whatever the passes left, which depends on its size, the machine and the pipeline.
 *
 * @param tensor The tensor to read or write.
 * @param what What is being done, for the message.
 * @throws std::logic_error when @p tensor has no storage, or is an intermediate and no replay is running.
 */
template <typename Tensor>
Tensor &readable(Tensor &tensor, char const *what) {
    refuse_if_scratch(tensor, what);
    if (!tensor.is_materialized()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "{}: tensor '{}' has no storage. A tensor a graph declared has none until the graph "
                                "materializes it, and an intermediate the graph owns gives it up after its last use in a "
                                "replay. Declare the tensor with intermediate=False to read it after execute().",
                                what, tensor.name());
    }
    return tensor;
}
} // namespace detail

/**
 * @class GeneralRuntimeTensor
 *
 * @brief Represents a tensor whose properties can be determined at runtime but not compile time.
 *
 * Mostly for the Python interface. For rank-templated calls, convert it to a TensorView.
 *
 * @tparam T The data type stored by the tensor.
 * @tparam Alloc The allocator used for the internal data.
 *
 * @versionadded{1.0.0}
 * @versionchangeddesc{2.0.0}
 *      This used to be RuntimeTensor. An allocator parameter was added, and RuntimeTensor is now an alias to this with the standard
 *      allocator.
 * @endversion
 */
template <typename T, typename Alloc>
struct
    // clang-format off
APIARY_EXPOSE
// Each (T, std::allocator<T>) is instantiated individually, as the allocator depends on T.
APIARY_BUFFER_PROTOCOL
APIARY_BUFFER_PROTOCOL_STD(data = exported_data, rank = rank, dim = dim, stride = stride, element_type = T)
APIARY_ITERATOR_STD(begin = begin, end = end)
APIARY_INDEX_PROTOCOL_STD(element_type = T, rank = rank, dim = dim, at_element = at_element, set_element = set_element, at_view = at_view, view_type = einsums::RuntimeTensorView<T>)
APIARY_INSTANTIATE_AS("RuntimeTensorF", GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("RuntimeTensorD", GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("RuntimeTensorC", GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("RuntimeTensorZ", GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    // clang-format on
    GeneralRuntimeTensor : public tensor_base::CoreTensor,
                           tensor_base::RuntimeTensorNoType,
                           design_pats::Lockable<std::recursive_mutex> {
  public:
    /**
     * @typedef Vector
     *
     * @brief Represents how the data is stored in the tensor.
     *
     * For device allocators, gpu::DeviceVector is used instead of std::vector
     * (mirrors the storage selection in GeneralTensor). On a device tensor,
     * host-only operations (iterators, scalar subscript, set_all) are
     * disabled. See IsDeviceTensor below.
     */
    using Vector =
        std::conditional_t<gpu::IsDeviceAllocatorV<Alloc>, gpu::DeviceVector<std::remove_cv_t<T>>, std::vector<std::remove_cv_t<T>, Alloc>>;

    using Allocator = Alloc;

    /// True if this runtime tensor uses device (GPU) memory. Mirrors
    /// GeneralTensor::IsDeviceTensor and gates the same set of host-only
    /// operations.
    static constexpr bool IsDeviceTensor = gpu::IsDeviceAllocatorV<Alloc>;

    /**
     * @typedef ValueType
     *
     * @brief Represents the data type stored in the tensor.
     */
    using ValueType = T;

    /**
     * @brief Compile-time rank sentinel; the actual rank is only known at
     *        runtime via @ref rank(). See @ref einsums::dynamic_rank for
     *        the semantics this triggers in compile-time rank checks.
     */
    static constexpr int Rank = dynamic_rank;

    /**
     * @typedef Pointer
     *
     * @brief Type for pointers contained by this object.
     */
    using Pointer = typename detail::TensorImpl<T>::pointer;

    /**
     * @typedef ConstPointer
     *
     * @brief Type for const pointers contained by this object.
     */
    using ConstPointer = typename detail::TensorImpl<T>::const_pointer;

    /**
     * @typedef Reference
     *
     * @brief Type for references to items in the object.
     */
    using Reference = typename detail::TensorImpl<T>::reference;

    /**
     * @typedef ConstReference
     *
     * @brief Type for const references to items in the object.
     */
    using ConstReference = typename detail::TensorImpl<T>::const_reference;

    APIARY_EXPOSE GeneralRuntimeTensor() noexcept = default;

    /**
     * @brief Tag type for deferred allocation.
     *
     * Constructs a shell tensor (valid metadata, no data) without allocating
     * backing storage. Mirrors GeneralTensor::DeferredAlloc with the same
     * semantics: data() returns a sentinel pointer until materialize() is called.
     */
    struct DeferredAlloc {};

    /// Tag value for deferred allocation constructors.
    static constexpr DeferredAlloc deferred_alloc{};

    /**
     * @brief Construct a shell runtime tensor with deferred allocation.
     *
     * Creates a tensor with valid dims/strides but no backing data. Used by
     * Workspace::declare_runtime_tensor and Graph::declare_runtime_tensor to
     * register a tensor that the MaterializationPass will allocate later
     * (potentially at a different size after distribution planning).
     */
    template <Container Dim>
    GeneralRuntimeTensor(DeferredAlloc, std::string name, Dim const &dims)
        : GeneralRuntimeTensor(DeferredAlloc{}, std::move(name), dims, default_row_major()) {}

    /// A deferred tensor laid out row-major when @p row_major is true, column-major otherwise.
    template <Container Dim>
    GeneralRuntimeTensor(DeferredAlloc, std::string name, Dim const &dims, bool row_major)
        : _name{std::move(name)}, _impl(reinterpret_cast<T *>(0x1), dims, row_major) {}

    GeneralRuntimeTensor(DeferredAlloc, std::string name, std::initializer_list<size_t> dims)
        : GeneralRuntimeTensor(DeferredAlloc{}, std::move(name), std::vector<size_t>(dims)) {}

    /**
     * @brief Default copy constructor.
     */
    GeneralRuntimeTensor(GeneralRuntimeTensor<T, Alloc> const &copy) : _name{copy._name}, _impl(copy.impl()), _aliased(copy._aliased) {
        // A copy gets a storage block of its own; sharing is opt-in, through
        // shallow_alias().
        _storage->copy_owned_from(copy.vector_data());
        // An aliased tensor owns no buffer; keep _impl pointing at the external
        // one (copy.impl() already carries it) rather than repointing at our
        // empty block.
        if (copy._storage->external != nullptr) {
            // Arena-backed (materialize_into) source: deep-copy into owned
            // storage; the copy must not share the source's arena slot.
            _storage->resize_owned(_impl.size());
            std::memcpy(_storage->owned.data(), copy._storage->external, _impl.size() * sizeof(T));
            _impl.set_data(_storage->owned.data());
        } else if (!_aliased) {
            _impl.set_data(_storage->owned.data());
        }
    }

    /**
     * @brief Move constructor. The storage block changes owner without being copied.
     *
     * Views and captured graphs that share the block follow the data to this tensor. @p other is left an
     * empty tensor with a block of its own. The liveness token is not moved: it names the object at an
     * address, and this one is a different object.
     */
    GeneralRuntimeTensor(GeneralRuntimeTensor<T, Alloc> &&other) noexcept
        : _storage{std::exchange(other._storage, detail::make_storage_block<T, Vector>())}, _name{std::move(other._name)},
          _impl{std::exchange(other._impl, detail::TensorImpl<T>{})}, _seen_generation{std::exchange(other._seen_generation, 0)},
          _aliased{std::exchange(other._aliased, false)}, _symmetry{std::move(other._symmetry)},
          _pending_init{std::exchange(other._pending_init, PendingInit::None)} {}

    /**
     * @brief Copy with a different allocator.
     *
     * Handles host↔device transfers automatically when copying between
     * host runtime tensors and GPU runtime tensors (mirrors
     * GeneralTensor's cross-allocator ctor).
     */
    template <typename Alloc2>
    GeneralRuntimeTensor(GeneralRuntimeTensor<T, Alloc2> const &copy) : _name{copy.name()}, _impl(copy.impl()) {
        constexpr bool other_is_device = gpu::IsDeviceAllocatorV<Alloc2>;
        constexpr bool this_is_device  = IsDeviceTensor;

        _storage->resize_owned(_impl.size());
        _impl.set_data(_storage->owned.data());

        size_t const bytes = _impl.size() * sizeof(T);

        if constexpr (this_is_device && !other_is_device) {
            gpu::memcpy_host_to_device(_storage->owned.data(), copy.data(), bytes);
        } else if constexpr (!this_is_device && other_is_device) {
            gpu::memcpy_device_to_host(_storage->owned.data(), copy.data(), bytes);
        } else if constexpr (this_is_device && other_is_device) {
            gpu::memcpy_device_to_device(_storage->owned.data(), copy.data(), bytes);
        } else {
            std::memcpy(_storage->owned.data(), copy.data(), bytes);
        }
    }

    /**
     * @brief Create a new runtime tensor with the given name and dimensions.
     *
     * @param name the new name of the tensor.
     * @param dims The dimensions of the tensor.
     * @param row_major Lay the elements out in row-major order instead of column-major.
     */
    template <Container Dim>
    GeneralRuntimeTensor(std::string name, Dim const &dims, bool row_major) : _name{std::move(name)}, _impl(nullptr, dims, row_major) {
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());
    }

    /**
     * @brief Create a new runtime tensor with the given dimensions.
     *
     * @param dims The dimensions of the tensor.
     * @param row_major Lay the elements out in row-major order instead of column-major.
     */
    template <Container Dim>
    explicit GeneralRuntimeTensor(Dim const &dims, bool row_major) : _impl(nullptr, dims, row_major) {
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());
    }

    /**
     * @brief Create a new runtime tensor with the given name and dimensions using an initializer list.
     *
     * @param name the new name of the tensor.
     * @param dims The dimensions of the tensor as an initializer list.
     * @param row_major Lay the elements out in row-major order instead of column-major.
     */
    GeneralRuntimeTensor(std::string name, std::initializer_list<size_t> dims, bool row_major)
        : GeneralRuntimeTensor(name, std::vector<size_t>(dims), row_major) {}

    /**
     * @brief Create a new runtime tensor with the given dimensions using an initializer list.
     *
     * @param dims The dimensions of the tensor as an initializer list.
     * @param row_major Lay the elements out in row-major order instead of column-major.
     */
    explicit GeneralRuntimeTensor(std::initializer_list<size_t> dims, bool row_major)
        : GeneralRuntimeTensor(std::vector<size_t>(dims), row_major) {}

    /**
     * @brief Create a new runtime tensor with the given name and dimensions.
     *
     * @param name the new name of the tensor.
     * @param dims The dimensions of the tensor.
     */
    template <Container Dim>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER(Dim = std::vector<size_t>) GeneralRuntimeTensor(std::string name, Dim const &dims)
        : _name{std::move(name)}, _impl(nullptr, dims, default_row_major()) {
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());
    }

    /**
     * @brief Create a new runtime tensor with the given dimensions.
     *
     * @param dims The dimensions of the tensor.
     */
    template <Container Dim>
    explicit GeneralRuntimeTensor(Dim const &dims) : _impl(nullptr, dims, default_row_major()) {
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());
    }

    /**
     * @brief Create a new runtime tensor with the given name and dimensions using an initializer list.
     *
     * @param name the new name of the tensor.
     * @param dims The dimensions of the tensor as an initializer list.
     */
    GeneralRuntimeTensor(std::string name, std::initializer_list<size_t> dims)
        : GeneralRuntimeTensor(name, std::vector<size_t>(dims), default_row_major()) {}

    /**
     * @brief Create a new runtime tensor with the given dimensions using an initializer list.
     *
     * @param dims The dimensions of the tensor as an initializer list.
     */
    explicit GeneralRuntimeTensor(std::initializer_list<size_t> dims)
        : GeneralRuntimeTensor(std::vector<size_t>(dims), default_row_major()) {}

    /**
     * @brief Copy a tensor into a runtime tensor.
     *
     * The data from the tensor will be copied, not mapped. If you want to alias the data, use a RuntimeTensorView instead.
     *
     * @param copy The tensor to copy.
     */
    template <size_t Rank, typename Alloc2>
    GeneralRuntimeTensor(GeneralTensor<T, Rank, Alloc2> const &copy) : _name{copy.name()}, _impl(nullptr, copy.dims(), copy.strides()) {
        constexpr bool other_is_device = gpu::IsDeviceAllocatorV<Alloc2>;
        constexpr bool this_is_device  = IsDeviceTensor;

        _storage->resize_owned(copy.size());
        _impl.set_data(_storage->owned.data());

        size_t const bytes = copy.size() * sizeof(T);

        if constexpr (this_is_device && !other_is_device) {
            gpu::memcpy_host_to_device(_storage->owned.data(), copy.data(), bytes);
        } else if constexpr (!this_is_device && other_is_device) {
            gpu::memcpy_device_to_host(_storage->owned.data(), copy.data(), bytes);
        } else if constexpr (this_is_device && other_is_device) {
            gpu::memcpy_device_to_device(_storage->owned.data(), copy.data(), bytes);
        } else {
            std::memcpy(_storage->owned.data(), copy.data(), bytes);
        }
    }

    template <size_t Rank, typename Alloc2>
    GeneralRuntimeTensor(GeneralTensor<T, Rank, Alloc2> &&copy) noexcept : _name{std::move(copy.name())}, _impl{std::move(copy.impl())} {
        _storage->adopt_owned(std::move(copy.vector_data()));
        _impl.set_data(_storage->owned.data());
    }

    /**
     * @brief Copy a tensor view into a runtime tensor.
     *
     * The data from the tensor will be copied, not mapped. If you want to alias the data, use a RuntimeTensorView instead.
     *
     * @param copy The tensor view to copy.
     */
    template <size_t Rank>
    GeneralRuntimeTensor(TensorView<T, Rank> const &copy) : _impl(nullptr, copy.dims()) {
        static_assert(!IsDeviceTensor, "Constructing a device runtime tensor from a host TensorView is not supported. "
                                       "Construct a host RuntimeTensor first, then cross-allocator-copy into a RuntimeGPUTensor.");
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(copy.impl(), _impl);
    }

    /**
     * @brief Copy a tensor view into a runtime tensor.
     *
     * The data from the tensor will be copied, not mapped. If you want to alias the data, use a RuntimeTensorView instead.
     *
     * @param copy The tensor view to copy.
     */
    GeneralRuntimeTensor(RuntimeTensorView<T> const &copy) : _impl(nullptr, copy.dims()) {
        static_assert(!IsDeviceTensor, "Constructing a device runtime tensor from a RuntimeTensorView is not supported. "
                                       "Views carry no allocator information; copy into a host RuntimeTensor first.");
        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(copy.impl(), _impl);
    }

    // HIP clang doesn't like it when this is defaulted.
    virtual ~GeneralRuntimeTensor() {}

    /**
     * @brief Set all of the data in the tensor to zero.
     */
    APIARY_EXPOSE virtual void zero() {
        if constexpr (IsDeviceTensor) {
            gpu::device_memset(_storage->owned.data(), 0, _storage->owned.size() * sizeof(T));
        } else {
            // Through the impl, which points at the live buffer whether owned, aliased or external.
            if (!is_materialized()) {
                return; // deferred: no storage yet, and _impl holds the release sentinel
            }
            detail::copy_to(T{0.0}, _impl);
        }
    }

    /**
     * @brief Set all of the data in the tensor to the same value.
     *
     * @param val The value to fill the tensor with.
     *
     * Not supported on device runtime tensors; throws at runtime.
     * (set_all is virtual, so its body is instantiated for the v-table
     * even if never called; we branch with if constexpr instead of
     * static_assert to keep the device variant compilable.)
     */
    APIARY_EXPOSE virtual void set_all(T val) {
        if constexpr (IsDeviceTensor) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "set_all() is not supported for device runtime tensors. Use a GPU kernel instead.");
        } else {
            // Same storage cases as zero(): the owned buffer is empty for aliased and
            // arena-backed tensors, so filling it silently did nothing.
            if (!is_materialized()) {
                return; // deferred: no storage yet
            }
            detail::copy_to(val, _impl);
        }
    }

    /**
     * @brief Flat-element iterators (LegacyForwardIterator).
     *
     * Iterate over the storage in linear memory order. Used by Python's
     * iteration protocol via APIARY_ITERATOR_STD; for C++ callers,
     * also enables range-for and STL algorithms over the tensor's elements.
     * This iterates elements, not rows. For row-iteration, take
     * sub-views first.
     *
     * Disabled for device runtime tensors, because gpu::DeviceVector has no
     * iterators and device memory is not host-accessible.
     *
     * They iterate the live storage (owned, aliased or external); a deferred tensor yields an empty range.
     */
    auto begin() noexcept
        requires(!IsDeviceTensor)
    {
        return is_materialized() ? data() : Pointer{nullptr};
    }
    auto end() noexcept
        requires(!IsDeviceTensor)
    {
        return is_materialized() ? data() + _impl.size() : Pointer{nullptr};
    }
    auto begin() const noexcept
        requires(!IsDeviceTensor)
    {
        return is_materialized() ? data() : ConstPointer{nullptr};
    }
    auto end() const noexcept
        requires(!IsDeviceTensor)
    {
        return is_materialized() ? data() + _impl.size() : ConstPointer{nullptr};
    }
    auto cbegin() const noexcept
        requires(!IsDeviceTensor)
    {
        return begin();
    }
    auto cend() const noexcept
        requires(!IsDeviceTensor)
    {
        return end();
    }

    /**
     * @brief Get the pointer to the stored data.
     *
     * For an aliased tensor (@ref alias_to) the data lives in an external
     * buffer, not the owned one, so return the impl's pointer.
     */
    [[nodiscard]] Pointer data() noexcept { return (_aliased || _storage->external != nullptr) ? _impl.data() : _storage->owned.data(); }

    /**
     * @brief The pointer the buffer protocol exports: data(), for a tensor that has storage.
     *
     * @throws std::logic_error when the tensor has none (see @ref detail::readable), rather than
     *         exporting a null pointer that numpy would replace with an uninitialized array.
     */
    [[nodiscard]] Pointer exported_data() { return detail::readable(*this, "buffer export").data(); }

    /**
     * @copydoc data()
     */
    [[nodiscard]] ConstPointer data() const noexcept {
        return (_aliased || _storage->external != nullptr) ? _impl.data() : _storage->owned.data();
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param index A collection of integers to use as the index.
     */
    template <Container Storage>
    [[nodiscard]] Pointer data(Storage const &index) {
        return _impl.data(index);
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param index A collection of integers to use as the index.
     */
    template <Container Storage>
    [[nodiscard]] ConstPointer data(Storage const &index) const {
        return _impl.data(index);
    }

    /**
     * @brief Subscript into the tensor, checking for validity of the index.
     *
     * This function will check the indices. If an index is negative, it will be wrapped around.
     * It will also make sure that the indices aren't too big. It will also check to see that
     * the correct number of indices were passed.
     *
     * @param index The index to use for the subscript.
     */
    template <Container Storage>
        requires(!std::is_base_of_v<Range, typename Storage::value_type> && !std::is_base_of_v<Range, Storage> && !IsDeviceTensor)
    Reference operator()(Storage const &index) {
        return _impl.subscript(index);
    }

    /**
     * @brief Subscript into the tensor, checking for validity of the index.
     *
     * This function will check the indices. If an index is negative, it will be wrapped around.
     * It will also make sure that the indices aren't too big. It will also check to see that
     * the correct number of indices were passed.
     *
     * @param index The index to use for the subscript.
     */
    template <Container Storage>
        requires(!std::is_base_of_v<Range, typename Storage::value_type> && !std::is_base_of_v<Range, Storage> && !IsDeviceTensor)
    ConstReference operator()(Storage const &index) const {
        return _impl.subscript(index);
    }

    /**
     * @brief Read a single element by full integer index.
     *
     * Pure-C++ entry point used by APIARY_INDEX_PROTOCOL_STD.
     * The index vector must have one entry per axis (length == rank()),
     * each in [0, dim(i)). Negative-index normalization happens at the
     * Python layer before this is called; the C++ entry point assumes
     * non-negative, in-range indices. Disabled for device tensors, since
     * scalar reads of GPU memory must go through gpu::memcpy_device_to_host.
     */
    T at_element(std::vector<std::int64_t> const &idx) const {
        static_assert(!IsDeviceTensor, "at_element() is not supported for device runtime tensors.");
        detail::readable(*this, "element read");
        return _impl.subscript(idx);
    }

    /**
     * @brief Write a single element by full integer index.
     *
     * Pure-C++ entry point used by APIARY_INDEX_PROTOCOL_STD.
     * Same preconditions as at_element.
     */
    void set_element(std::vector<std::int64_t> const &idx, T value) {
        static_assert(!IsDeviceTensor, "set_element() is not supported for device runtime tensors.");
        detail::readable(*this, "element write");
        _impl.subscript(idx) = value;
    }

    /**
     * @brief Build a sub-view from a per-axis SliceSpec vector.
     *
     * Pure-C++ entry point used by APIARY_INDEX_PROTOCOL_STD's
     * view-returning paths. The spec vector must have one entry per axis
     * (length == rank()). Each axis's contribution to the resulting
     * view depends on its kind:
     *   - ``Index``  collapses the axis (rank reduces by 1)
     *   - ``Range``  keeps the axis with new dim ``ceil((stop-start)/step)``
     *                and stride ``parent.stride(axis) * step``
     *   - ``Full``   keeps the axis verbatim
     *
     * Negative indices and slice bounds are normalized at the Python
     * layer; this entry point assumes already-normalized non-negative
     * values. A negative step throws ``std::invalid_argument``: view
     * strides are unsigned, so an axis cannot be walked backwards.
     */
    RuntimeTensorView<T> at_view(std::vector<einsums::SliceSpec> const &specs) const {
        std::size_t const r = _impl.rank();
        if (specs.size() != r) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "at_view: spec count {} does not match tensor rank {}", specs.size(), r);
        }
        std::vector<std::size_t> view_dims;
        std::vector<std::size_t> view_strides;
        std::vector<std::size_t> offsets(r, 0);
        view_dims.reserve(r);
        view_strides.reserve(r);
        for (std::size_t i = 0; i < r; ++i) {
            auto const &s = specs[i];
            switch (s.kind) {
            case einsums::SliceSpec::Kind::Index:
                offsets[i] = static_cast<std::size_t>(s.index);
                // Axis collapses, so omit it from view_dims/view_strides.
                break;
            case einsums::SliceSpec::Kind::Range: {
                // A view's strides are unsigned, so it cannot walk an axis backwards.
                // Reject a negative step rather than return an empty view.
                if (s.step < 0) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "at_view: axis {} has step {}; negative slice steps are not supported",
                                            i, s.step);
                }
                offsets[i]              = static_cast<std::size_t>(s.start);
                std::int64_t const span = s.stop - s.start;
                std::int64_t const step = s.step != 0 ? s.step : 1;
                std::int64_t const n    = step > 0 ? (span + step - 1) / step : 0;
                view_dims.push_back(static_cast<std::size_t>(n < 0 ? 0 : n));
                view_strides.push_back(_impl.stride(i) * static_cast<std::size_t>(step));
                break;
            }
            case einsums::SliceSpec::Kind::Full:
                offsets[i] = 0;
                view_dims.push_back(_impl.dim(i));
                view_strides.push_back(_impl.stride(i));
                break;
            }
        }
        return RuntimeTensorView<T>(*this, view_dims, view_strides, offsets);
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param args A collection of integers to use as the index.
     */
    template <std::integral... Args>
    [[nodiscard]] Pointer data(Args &&...args) {
        return _impl.data(std::forward<Args>(args)...);
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param args A collection of integers to use as the index.
     */
    template <std::integral... Args>
    [[nodiscard]] ConstPointer data(Args &&...args) const {
        return _impl.data(std::forward<Args>(args)...);
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param args A collection of integers to use as the index.
     */
    template <std::integral... Args>
    [[nodiscard]] Pointer data(Args const &...args) {
        return _impl.data(args...);
    }

    /**
     * @brief Get the pointer to the stored data starting at the given index.
     *
     * @param args A collection of integers to use as the index.
     */
    template <std::integral... Args>
    [[nodiscard]] ConstPointer data(Args const &...args) const {
        return _impl.data(args...);
    }

    Reference operator()()
        requires(!IsDeviceTensor)
    {
        return *_impl.data();
    }

    ConstReference operator()() const
        requires(!IsDeviceTensor)
    {
        return *_impl.data();
    }

    /**
     * @brief Subscript into the tensor, checking for validity of the index.
     *
     * This function will check the indices. If an index is negative, it will be wrapped around.
     * It will also make sure that the indices aren't too big. If fewer indices than necessary
     * are passed, it will throw an error. This will hopefully change in the future to allow for
     * the creation of views. It will still throw an error when too many arguments are passed.
     *
     * @param args The index to use for the subscript.
     *
     * @todo std::variant can't handle references. We may be able to make our own, but for right now,
     * this will not be able to handle the wrong number of arguments.
     */
    template <std::integral... Args>
        requires(!IsDeviceTensor)
    Reference operator()(Args const &...args) {
        return _impl.subscript(args...);
    }

    /**
     * @brief Subscript into the tensor, checking for validity of the index.
     *
     * This function will check the indices. If an index is negative, it will be wrapped around.
     * It will also make sure that the indices aren't too big. If too few indices are passed,
     * it will create a view.
     *
     * @param args The index to use for the subscript.
     */
    template <std::integral... Args>
        requires(!IsDeviceTensor)
    ConstReference operator()(Args const &...args) const {
        return _impl.subscript(args...);
    }

    /**
     * @brief Subscripts into the tensor with ranges.
     *
     * This function creates a view based on the ranges passed in.
     *
     * @param args The indices to use. Can be integers, ranges, or All.
     */
    template <typename... Args>
        requires requires {
            requires(std::is_same_v<Range, Args> || ... || false) || (std::is_same_v<AllT, Args> || ... || false);
            requires !(std::is_integral_v<Args> && ... && true);
        }
    RuntimeTensorView<T> const operator()(Args const &...args) const {
        return RuntimeTensorView<T>(detail::viewable(*this, "subscript").impl().subscript(args...), _storage);
    }

    /**
     * @brief Subscripts into the tensor with ranges.
     *
     * This function creates a view based on the ranges passed in.
     *
     * @param args The indices to use. Can be integers, ranges, or All.
     */
    template <typename... Args>
        requires requires {
            requires(std::is_same_v<Range, Args> || ... || false) || (std::is_same_v<AllT, Args> || ... || false);
            requires !(std::is_integral_v<Args> && ... && true);
        }
    RuntimeTensorView<T> operator()(Args const &...args) {
        return RuntimeTensorView<T>(detail::viewable(*this, "subscript").impl().subscript(args...), _storage);
    }

    /**
     * @brief Copy the data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <size_t Rank, typename Alloc2>
    GeneralRuntimeTensor &operator=(GeneralTensor<T, Rank, Alloc2> const &other) {
        _impl = other.impl();

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        constexpr bool other_is_device = gpu::IsDeviceAllocatorV<Alloc2>;
        size_t const   bytes           = _impl.size() * sizeof(T);

        if constexpr (IsDeviceTensor && !other_is_device) {
            gpu::memcpy_host_to_device(_storage->owned.data(), other.data(), bytes);
        } else if constexpr (!IsDeviceTensor && other_is_device) {
            gpu::memcpy_device_to_host(_storage->owned.data(), other.data(), bytes);
        } else if constexpr (IsDeviceTensor && other_is_device) {
            gpu::memcpy_device_to_device(_storage->owned.data(), other.data(), bytes);
        } else {
            detail::copy_to(other.impl(), _impl);
        }

        return *this;
    }

    /**
     * @brief Copy the data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther, size_t Rank, typename Alloc2>
    GeneralRuntimeTensor &operator=(GeneralTensor<TOther, Rank, Alloc2> const &other) {
        static_assert(!IsDeviceTensor,
                      "Element-type-converting copy is not supported for device runtime tensors — would require a GPU kernel.");
        _impl = other.impl();

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy the data from one tensor view into this tensor.
     *
     * @param other The tensor view to copy from.
     */
    template <typename TOther, size_t Rank>
    GeneralRuntimeTensor &operator=(TensorView<TOther, Rank> const &other) {
        static_assert(!IsDeviceTensor, "Copy from a host TensorView is not supported for device runtime tensors.");
        _impl = detail::TensorImpl<T>(nullptr, other.dims());

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy the data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    GeneralRuntimeTensor &operator=(GeneralRuntimeTensor<T, Alloc> const &other) {
        if (this == &other) {
            return *this;
        }
        _impl = other.impl();

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        if constexpr (IsDeviceTensor) {
            gpu::memcpy_device_to_device(_storage->owned.data(), other.data(), _impl.size() * sizeof(T));
        } else {
            detail::copy_to(other.impl(), _impl);
        }

        return *this;
    }

    /**
     * @brief Move assignment. Takes @p other's storage block when nothing else shares this tensor's.
     *
     * Assignment writes into this tensor's block, and views and captured graphs that share it see the new
     * data; a graph captured once and replayed after its inputs are reassigned depends on that. Swapping
     * in @p other's block would leave them reading the old one, so while the block is shared this copies,
     * as copy assignment does. Otherwise it is the move constructor's transfer, and this tensor keeps its
     * own liveness token.
     *
     * @param other The tensor to move from.
     */
    // NOLINTNEXTLINE(performance-noexcept-move-constructor): the shared-block path copies, and copying allocates.
    GeneralRuntimeTensor &operator=(GeneralRuntimeTensor<T, Alloc> &&other) {
        if (this == &other) {
            return *this;
        }
        if (_storage.use_count() > 1) {
            return *this = std::as_const(other);
        }

        _storage         = std::exchange(other._storage, detail::make_storage_block<T, Vector>());
        _name            = std::move(other._name);
        _impl            = std::exchange(other._impl, detail::TensorImpl<T>{});
        _seen_generation = std::exchange(other._seen_generation, 0);
        _aliased         = std::exchange(other._aliased, false);
        _symmetry        = std::move(other._symmetry);
        _pending_init    = std::exchange(other._pending_init, PendingInit::None);

        return *this;
    }

    template <typename Alloc2>
    GeneralRuntimeTensor &operator=(GeneralRuntimeTensor<T, Alloc2> const &other) {
        _impl = other.impl();

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        constexpr bool other_is_device = gpu::IsDeviceAllocatorV<Alloc2>;
        size_t const   bytes           = _impl.size() * sizeof(T);

        if constexpr (IsDeviceTensor && !other_is_device) {
            gpu::memcpy_host_to_device(_storage->owned.data(), other.data(), bytes);
        } else if constexpr (!IsDeviceTensor && other_is_device) {
            gpu::memcpy_device_to_host(_storage->owned.data(), other.data(), bytes);
        } else if constexpr (IsDeviceTensor && other_is_device) {
            gpu::memcpy_device_to_device(_storage->owned.data(), other.data(), bytes);
        } else {
            detail::copy_to(other.impl(), _impl);
        }

        return *this;
    }

    /**
     * @brief Copy the data from one tensor view into this tensor.
     *
     * @param other The tensor view to copy from.
     *
     * Not supported on device runtime tensors; throws at runtime.
     * (operator= is virtual, so its body is instantiated for the v-table
     * even on device. Branch with if constexpr to keep the device
     * variant compilable.)
     */
    virtual GeneralRuntimeTensor &operator=(RuntimeTensorView<T> const &other) {
        if constexpr (IsDeviceTensor) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Copy from a RuntimeTensorView is not supported for device runtime tensors.");
        } else {
            _impl = detail::TensorImpl<T>(nullptr, other.dims());

            _storage->resize_owned(_impl.size());

            _impl.set_data(_storage->owned.data());

            detail::copy_to(other.impl(), _impl);
        }

        return *this;
    }

    /**
     * @brief Copy the data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther, typename Alloc2>
    GeneralRuntimeTensor &operator=(GeneralRuntimeTensor<TOther, Alloc2> const &other) {
        static_assert(!IsDeviceTensor,
                      "Element-type-converting copy is not supported for device runtime tensors — would require a GPU kernel.");
        _impl = other.impl();

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy the data from one tensor view into this tensor.
     *
     * @param other The tensor view to copy from.
     */
    template <typename TOther>
    GeneralRuntimeTensor &operator=(RuntimeTensorView<TOther> const &other) {
        static_assert(!IsDeviceTensor, "Copy from a RuntimeTensorView is not supported for device runtime tensors.");
        _impl = detail::TensorImpl<T>(nullptr, other.dims());

        _storage->resize_owned(_impl.size());

        _impl.set_data(_storage->owned.data());

        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Fill the tensor with the given value.
     *
     * @param value The value to fill the tensor with.
     */
    virtual GeneralRuntimeTensor &operator=(T value) {
        set_all(value);
        return *this;
    }

    // Element-wise compound assignment: host only.
    template <typename TOther>
        requires(!IsDeviceTensor)
    GeneralRuntimeTensor &operator+=(TOther const &b) {
        detail::add_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor)
    GeneralRuntimeTensor &operator-=(TOther const &b) {
        detail::sub_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor)
    GeneralRuntimeTensor &operator*=(TOther const &b) {
        detail::mult_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor)
    GeneralRuntimeTensor &operator/=(TOther const &b) {
        detail::div_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor) && requires(TOther t) {
            { t.impl() };
        }
    GeneralRuntimeTensor &operator+=(TOther const &b) {
        detail::add_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor) && requires(TOther t) {
            { t.impl() };
        }
    GeneralRuntimeTensor &operator-=(TOther const &b) {
        detail::sub_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor) && requires(TOther t) {
            { t.impl() };
        }
    GeneralRuntimeTensor &operator*=(TOther const &b) {
        detail::mult_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires(!IsDeviceTensor) && requires(TOther t) {
            { t.impl() };
        }
    GeneralRuntimeTensor &operator/=(TOther const &b) {
        detail::div_assign(b.impl(), _impl);

        return *this;
    }

    template <size_t Rank>
    operator TensorView<T, Rank>() {
        return TensorView<T, Rank>(_impl, _storage);
    }

    template <size_t Rank>
    operator TensorView<T, Rank> const() const {
        return TensorView<T, Rank>(_impl, _storage);
    }
    /**
     * @brief Get the length of the tensor along a given axis.
     *
     * @param d The axis to query. Negative values will wrap around.
     */
    [[nodiscard]] APIARY_EXPOSE virtual size_t dim(int d) const { return _impl.dim(d); }

    /**
     * @brief Get the dimensions of the tensor.
     */
    [[nodiscard]] virtual ShapeVector<size_t> dims() const noexcept { return _impl.dims(); }

    /**
     * @brief Return the vector containing the data stored by the tensor.
     */
    [[nodiscard]] virtual Vector const &vector_data() const { return _storage->owned; }

    /**
     * @brief Return the vector containing the data stored by the tensor.
     */
    [[nodiscard]] virtual Vector &vector_data() { return _storage->owned; }

    /**
     * @brief This tensor's refcounted storage block.
     *
     * Hold it to keep the buffer alive independently of this wrapper, and read
     * @c StorageBase::base through it rather than caching @ref data(), which
     * goes stale across materialize / materialize_into / release / resize.
     *
     * An @ref alias_to tensor owns no buffer, so its block is empty and this is
     * not what keeps its memory alive; the caller guaranteed that separately.
     */
    [[nodiscard]] std::shared_ptr<detail::StorageBlock<T, Vector>> const &storage() const noexcept { return _storage; }

    /**
     * @brief A second wrapper over the same storage.
     *
     * Same element type, dims and strides as this tensor, sharing the buffer
     * rather than copying it: writes through either are visible to both. Copy
     * construction deliberately does not do this, so sharing is always
     * something the caller asked for by name.
     *
     * Graph capture uses it to hold an operand by value without deep-copying,
     * which is what lets a captured tensor go out of scope before
     * ``execute()``.
     */
    [[nodiscard]] GeneralRuntimeTensor shallow_alias() const { return GeneralRuntimeTensor(detail::SharedStorageTag{}, *this); }

    /// @copydoc GeneralRuntimeTensor::shallow_alias
    ///
    /// The in-place form. See @ref einsums::detail::SharedStorageTag for why
    /// building an alias through @c make_shared needs its own constructor.
    GeneralRuntimeTensor(detail::SharedStorageTag /*unused*/, GeneralRuntimeTensor const &src)
        : _storage(src._storage), _name(src._name), _impl(src._impl), _aliased(src._aliased), _pending_init(src._pending_init) {
        if (src._symmetry)
            _symmetry = std::make_unique<SymmetryDescriptor>(*src._symmetry);
    }

    /**
     * @brief Get the stride along a given axis.
     *
     * @param d The axis to query. Negative values will wrap around.
     */
    [[nodiscard]] APIARY_EXPOSE virtual size_t stride(int d) const { return _impl.stride(d); }

    /**
     * @brief Return the strides of the tensor.
     */
    [[nodiscard]] virtual ShapeVector<size_t> strides() const noexcept { return _impl.strides(); }

    /**
     * @brief Create a rank-1 view of the tensor.
     */
    [[nodiscard]] virtual auto to_rank_1_view() const -> RuntimeTensorView<T> {
        std::vector<size_t> dim{size()};

        return RuntimeTensorView<T>{*this, dim};
    }

    /**
     * @brief Returns the linear size of the tensor.
     *
     * The element count implied by the dims, which is what materialize()
     * allocates. Not the owned buffer's length: alias_to() and
     * materialize_into() empty the owned buffer while the tensor is fully usable, so
     * reporting that buffer's size gave 0 for aliased and arena-backed tensors.
     * A deferred tensor reports the count it will have once materialized;
     * use is_materialized() to ask whether storage exists.
     */
    [[nodiscard]] APIARY_EXPOSE APIARY_GETTER("size") virtual auto size() const -> size_t { return _impl.size(); }

    /**
     * @brief Returns whether the tensor sees all of the underlying data.
     *
     * This type of tensor will always see all of its underlying data, so this will always be true.
     */
    [[nodiscard]] virtual bool full_view_of_underlying() const noexcept { return true; }

    /**
     * @brief Get the rank of the tensor.
     */
    [[nodiscard]] APIARY_EXPOSE virtual size_t rank() const noexcept { return _impl.rank(); }

    /**
     * @brief Set the name of the tensor.
     *
     * @param new_name The new name of the tensor.
     */
    APIARY_SETTER("name") virtual void set_name(std::string const &new_name) { this->_name = new_name; }

    /**
     * @brief Get the name of the tensor.
     */
    [[nodiscard]] APIARY_GETTER("name") virtual std::string const &name() const noexcept { return this->_name; }

    [[nodiscard]] virtual detail::TensorImpl<T> &impl() noexcept { return _impl; }

    [[nodiscard]] virtual detail::TensorImpl<T> const &impl() const noexcept { return _impl; }

    [[nodiscard]] bool is_row_major() const { return _impl.is_row_major(); }

    [[nodiscard]] bool is_column_major() const { return _impl.is_column_major(); }

    // Zero-copy reversed-axis view, Python's ``.T``. KEEP_ALIVE(0,1) ties storage.
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> transpose_view() {
        return RuntimeTensorView<T>(detail::viewable(*this, "transpose_view").impl().transpose_view(), _storage);
    }

    [[nodiscard]] RuntimeTensorView<T> const transpose_view() const {
        return RuntimeTensorView<T>(detail::viewable(*this, "transpose_view").impl().transpose_view(), _storage);
    }

    // Zero-copy view, axis i taking parent axis perm[i]; eager ``.transpose(axes)``. KEEP_ALIVE(0,1).
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> permute_view(std::vector<size_t> const &perm) {
        return RuntimeTensorView<T>(detail::viewable(*this, "permute_view").impl().permute_view(perm), _storage);
    }

    // Zero-copy reshape; throws rather than copying when the strides do not allow it. KEEP_ALIVE(0,1).
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> reshape_view(std::vector<size_t> const &new_dims) {
        return RuntimeTensorView<T>(detail::viewable(*this, "reshape_view").impl().reshape_view(new_dims), _storage);
    }

    [[nodiscard]] RuntimeTensorView<T> const reshape_view(std::vector<size_t> const &new_dims) const {
        return RuntimeTensorView<T>(detail::viewable(*this, "reshape_view").impl().reshape_view(new_dims), _storage);
    }

    // Whether reshape_view would succeed, for callers that have a fallback.
    [[nodiscard]] APIARY_EXPOSE bool reshapable_as_view(std::vector<size_t> const &new_dims) const {
        return _impl.reshapable_as_view(new_dims);
    }

    [[nodiscard]] RuntimeTensorView<T> to_row_major() {
        return RuntimeTensorView<T>(detail::viewable(*this, "to_row_major").impl().to_row_major(), _storage);
    }

    [[nodiscard]] RuntimeTensorView<T> const to_row_major() const {
        return RuntimeTensorView<T>(detail::viewable(*this, "to_row_major").impl().to_row_major(), _storage);
    }

    [[nodiscard]] RuntimeTensorView<T> to_column_major() {
        return RuntimeTensorView<T>(detail::viewable(*this, "to_column_major").impl().to_column_major(), _storage);
    }

    [[nodiscard]] RuntimeTensorView<T> const to_column_major() const {
        return RuntimeTensorView<T>(detail::viewable(*this, "to_column_major").impl().to_column_major(), _storage);
    }

    template <std::integral... MultiIndex>
    [[nodiscard]] RuntimeTensorView<T> tie_indices(MultiIndex &&...index) {
        return RuntimeTensorView<T>(detail::viewable(*this, "tie_indices").impl().tie_indices(std::forward<MultiIndex>(index)...),
                                    _storage);
    }

    template <std::integral... MultiIndex>
    [[nodiscard]] RuntimeTensorView<T> const tie_indices(MultiIndex &&...index) const {
        return RuntimeTensorView<T>(detail::viewable(*this, "tie_indices").impl().tie_indices(std::forward<MultiIndex>(index)...),
                                    _storage);
    }

    // ── Symmetry metadata (as GeneralTensor; see Tensor/SymmetryOps.hpp) ─

    /// Declare the symmetry the tensor's values have. A promise, not a check: a graph that
    /// computes half of a contraction from it checks it before relying on it, and nothing else does.
    /// An empty descriptor clears the declaration.
    APIARY_EXPOSE void set_symmetry(SymmetryDescriptor desc) {
        if (desc.empty())
            _symmetry.reset();
        else
            _symmetry = std::make_unique<SymmetryDescriptor>(std::move(desc));
    }

    [[nodiscard]] SymmetryDescriptor const *symmetry() const noexcept { return _symmetry.get(); }

    /// Drop the declared symmetry.
    APIARY_EXPOSE void clear_symmetry() { _symmetry.reset(); }

    /// Whether a symmetry is declared.
    APIARY_EXPOSE [[nodiscard]] bool has_symmetry() const { return _symmetry && !_symmetry->empty(); }

    // ── Deferred-allocation lifecycle (as GeneralTensor, for the graph passes) ─

    /// Allocate backing storage (no-op if already materialized).
    /// Idempotent; safe to call repeatedly.
    void materialize() {
        if (is_materialized())
            return;
        _storage->resize_owned(_impl.size());
        _impl.set_data(_storage->owned.data());
    }

    /// Materialize into caller-provided storage instead of allocating.
    ///
    /// As GeneralTensor::materialize_into: @p ptr holds size() elements and outlives the tensor, which
    /// never frees it. For the MemoryPlanning arena. Idempotent for one pointer; host tensors only.
    void materialize_into(T *ptr)
        requires(!IsDeviceTensor)
    {
        materialize_into(ptr, nullptr);
    }

    /// Materialize into caller-provided storage that carries its own keepalive.
    ///
    /// Holding @p owner keeps @p ptr alive (a MemoryPool carve); dropping it frees the carve.
    void materialize_into(T *ptr, std::shared_ptr<void const> owner)
        requires(!IsDeviceTensor)
    {
        if (_storage->external == ptr) {
            return;
        }
        assert(_storage->external == nullptr && "materialize_into(): release() before switching external storage");
        assert(!_aliased && "materialize_into(): aliased tensors do not own storage to replace");
        // An owned buffer gives way to the external one; holding both would
        // waste the owned copy.
        _storage->attach_external(ptr, std::move(owner));
        _impl.set_data(ptr);
    }

    /// True when storage is owned, aliased or external, or none is needed (size 0).
    [[nodiscard]] bool is_materialized() const {
        return _aliased || _storage->external != nullptr || !_storage->owned.empty() || _impl.size() == 0;
    }

    /// Release backing storage, returning to the deferred state.
    ///
    /// Shape is kept; data() is a sentinel until materialize(). External storage is detached, not
    /// freed; a no-op for aliased tensors. Used by FreeInsertion.
    void release() {
        if (_aliased || !_storage->allocated())
            return;
        _storage->clear();
        _impl.set_data(reinterpret_cast<T *>(0x1)); // sentinel; dims/strides preserved
    }

    /// Re-seat this wrapper's cached data pointer on the storage block's current buffer.
    ///
    /// See @ref GeneralTensor::resync_storage.
    void resync_storage() noexcept {
        if (!_storage || _seen_generation == _storage->generation) {
            return;
        }
        _seen_generation = _storage->generation;
        if (_storage->base != nullptr) {
            _impl.set_data(static_cast<T *>(_storage->base));
        } else if (_impl.data() != nullptr) {
            _impl.set_data(reinterpret_cast<T *>(0x1));
        }
    }

    /// Re-point this tensor at an external buffer it does not own, a zero-copy
    /// alias, with the given layout.
    ///
    /// Owned storage is dropped; @p ptr must outlive the tensor. Experimental, for wrapping foreign
    /// blocks (a psi4 irrep block) as tiles without copying.
    void alias_to(T *ptr, bool row_major) {
        std::vector<size_t> d(_impl.rank());
        for (size_t i = 0; i < d.size(); ++i) {
            d[i] = _impl.dim(static_cast<int>(i));
        }
        _storage->clear(); // aliasing supersedes owned storage and any arena attachment
        _impl    = detail::TensorImpl<T>(ptr, d, row_major);
        _aliased = true;
    }

    /// Override the data pointer (the GPU executor's swap to a device shadow). Caller owns the lifetime.
    void set_data(Pointer ptr) noexcept { _impl.set_data(ptr); }

    /// Change the shape of a materialized tensor, discarding data (no-op if unchanged), as GeneralTensor.
    template <typename Dims>
        requires requires(Dims const &d) {
            d.begin();
            d.end();
            d.size();
        }
    void resize(Dims const &dims) {
        // No-op if shape unchanged.
        if (dims.size() == _impl.rank() && std::equal(_impl.dims().cbegin(), _impl.dims().cend(), dims.begin())) {
            return;
        }
        // The new impl, not committed yet. ``stored_row_major()``: ``is_row_major()`` says true below rank 2.
        detail::TensorImpl<T> new_impl(nullptr, dims, _impl.stored_row_major());
        // Resize data first, so a throw leaves everything consistent. Always into owned storage.
        _storage->detach_external();
        _storage->resize_owned(new_impl.size());
        // Data resize succeeded, so now commit.
        _impl = std::move(new_impl);
        _impl.set_data(_storage->owned.data());
    }

    /// Initializer-list overload for ergonomic call sites:
    /// ``t.resize({3, 4, 5})``. Same contract as the range form.
    void resize(std::initializer_list<size_t> dims) { resize(std::vector<size_t>(dims)); }

    /// Variadic ergonomic overload: ``t.resize(3, 4, 5)``.
    template <std::integral... Dims>
        requires(sizeof...(Dims) >= 1)
    void resize(Dims... dims) {
        resize(std::vector<size_t>{static_cast<size_t>(dims)...});
    }

    /// Change the shape of a deferred tensor without allocating (the distribution passes' local
    /// partition). Asserts it is not materialized.
    template <typename Dims>
        requires requires(Dims const &d) {
            d.begin();
            d.end();
            d.size();
        }
    void resize_deferred(Dims const &dims) {
        assert(!is_materialized() && "resize_deferred() must be called before materialize()");
        detail::TensorImpl<T> new_impl(reinterpret_cast<T *>(0x1), dims, _impl.stored_row_major());
        _impl = std::move(new_impl);
    }

    void resize_deferred(std::initializer_list<size_t> dims) { resize_deferred(std::vector<size_t>(dims)); }

    template <std::integral... Dims>
        requires(sizeof...(Dims) >= 1)
    void resize_deferred(Dims... dims) {
        resize_deferred(std::vector<size_t>{static_cast<size_t>(dims)...});
    }

    /// Lazily-created liveness token used by ComputeGraph's runtime validator;
    /// see make_handle.
    ///
    /// The validator watches it through a std::weak_ptr. Created on first request.
    [[nodiscard]] std::weak_ptr<void> liveness_token() const {
        if (!_life_token) {
            _life_token = std::make_shared<char>();
        }
        return _life_token;
    }

  protected:
    /// Refcounted backing storage, always non-null.
    ///
    /// ``owned`` or ``external`` (@ref materialize_into) storage, or empty for @ref alias_to. Shared so
    /// graph capture and views can keep it alive; copies still deep-copy.
    std::shared_ptr<detail::StorageBlock<T, Vector>> _storage{detail::make_storage_block<T, Vector>()};

    std::string _name{"(unnamed)"};

    detail::TensorImpl<T> _impl{};

    /// The @ref detail::StorageBase::generation this wrapper's @ref _impl was last
    /// seeded from. @see resync_storage
    size_t _seen_generation{0};

    /// _impl points at memory this tensor does not own (@ref alias_to): always materialized.
    bool _aliased{false};

    std::unique_ptr<SymmetryDescriptor> _symmetry{};

    /// Post-materialize init policy. See @ref GeneralTensor::_pending_init.
    PendingInit _pending_init{PendingInit::None};

    mutable std::shared_ptr<void> _life_token;

    template <typename TOther>
    friend struct RuntimeTensorView;

    template <typename TOther, typename Alloc2>
    friend struct GeneralRuntimeTensor;

  public:
    /// Pending post-materialize init kind. Defaults to ``None``.
    [[nodiscard]] PendingInit pending_init() const { return _pending_init; }

    /// Tag this tensor with a post-materialize init policy.
    void set_pending_init(PendingInit k) { _pending_init = k; }
};

/**
 * @class RuntimeTensorView
 *
 * @brief Represents a view of a tensor whose properties can be determined at runtime but not compile time.
 *
 * Like GeneralRuntimeTensor, this kind of view is unable to be used in many of the same ways as a tensor with compile-time rank, and is
 * mostly used for communication with the Python interface. To use it with rank-templated Einsums calls, convert it into a TensorView so
 * that the rank can be coerced at compile time.
 */
template <typename T>
struct APIARY_EXPOSE
// The same Python protocols as GeneralRuntimeTensor; at_view returns a nested view.
APIARY_BUFFER_PROTOCOL APIARY_BUFFER_PROTOCOL_STD(data = data, rank = rank, dim = dim, stride = stride, element_type = T)
APIARY_INDEX_PROTOCOL_STD(element_type = T, rank = rank, dim = dim, at_element = at_element, set_element = set_element, at_view = at_view,
                          view_type = einsums::RuntimeTensorView<T>) APIARY_INSTANTIATE_AS("RuntimeTensorViewF", RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("RuntimeTensorViewD", RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("RuntimeTensorViewC", RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("RuntimeTensorViewZ", RuntimeTensorView<std::complex<double>>) RuntimeTensorView
    : public tensor_base::CoreTensor,
      public tensor_base::RuntimeTensorNoType,
      public tensor_base::RuntimeTensorViewNoType,
      public design_pats::Lockable<std::recursive_mutex> {
  public:
    /**
     * @typedef ValueType
     *
     * @brief The data type stored by the tensor.
     */
    using ValueType = T;

    /**
     * @brief Compile-time rank sentinel; see @ref einsums::dynamic_rank.
     */
    static constexpr int Rank = dynamic_rank;

    /**
     * @typedef Pointer
     *
     * @brief Type for pointers contained by this object.
     */
    using Pointer = typename detail::TensorImpl<T>::pointer;

    /**
     * @typedef ConstPointer
     *
     * @brief Type for const pointers contained by this object.
     */
    using ConstPointer = typename detail::TensorImpl<T>::const_pointer;

    /**
     * @typedef Reference
     *
     * @brief Type for references to items in the object.
     */
    using Reference = typename detail::TensorImpl<T>::reference;

    /**
     * @typedef ConstReference
     *
     * @brief Type for const references to items in the object.
     */
    using ConstReference = typename detail::TensorImpl<T>::const_reference;

    RuntimeTensorView() = default;

    /**
     * @brief Default copy constructor.
     *
     * @param copy The tensor to copy.
     */
    RuntimeTensorView(RuntimeTensorView<T> const &copy) = default;

    /**
     * @brief Move constructor. The view and its keepalive on the parent's storage change owner.
     *
     * The liveness token is not moved: it names the object at an address, and this one is a different
     * object. There is no move assignment: assigning to a view writes into the viewed data, and an rvalue
     * does the same through the copy assignment.
     *
     * @param other The view to move.
     */
    RuntimeTensorView(RuntimeTensorView<T> &&other) noexcept
        : _name{std::move(other._name)}, _impl{std::exchange(other._impl, detail::TensorImpl<T>{})},
          _storage_ref{std::move(other._storage_ref)} {}

    /**
     * @brief Creates a new view based on another view.
     *
     * This view and the other view will share the same data pointer.
     *
     * @param view The tensor to view.
     */
    RuntimeTensorView(RuntimeTensor<T> const &view) : _impl{view.impl()}, _name{view.name()}, _storage_ref{view.storage()} {}

    /**
     * @brief Creates a view of a tensor with new dimensions specified.
     *
     * @param other The tensor to view.
     * @param dims The new dimensions for the view.
     */
    template <Container Dim>
    RuntimeTensorView(RuntimeTensor<T> const &other, Dim const &dims)
        : _impl{const_cast<Pointer>(detail::viewable(other, "view").data()), dims, other.impl().is_row_major()},
          _storage_ref{other.storage()} {}

    /**
     * @brief Creates a view of a tensor with new dimensions specified.
     *
     * @param other The tensor to view.
     * @param dims The new dimensions for the view.
     */
    template <Container Dim>
    RuntimeTensorView(RuntimeTensorView<T> const &other, Dim const &dims)
        : _impl(const_cast<Pointer>(other.data()), dims, other.impl().is_row_major()), _storage_ref{other.storage()} {}

    /**
     * @brief Creates a view of a tensor with new dimensions, strides, and offsets specified.
     *
     * @param other The tensor to view.
     * @param dims The new dimensions for the view.
     * @param strides The new strides for the view.
     * @param offsets The offsets for the view.
     */
    template <Container Dim, Container Stride, Container Offset, typename Alloc>
    RuntimeTensorView(GeneralRuntimeTensor<T, Alloc> const &other, Dim const &dims, Stride const &strides, Offset const &offsets)
        : _impl(const_cast<Pointer>(detail::viewable(other, "view").data(offsets)), dims, strides), _storage_ref{other.storage()} {}

    /**
     * @brief Creates a view of a tensor with new dimensions, strides, and offsets specified.
     *
     * @param other The tensor to view.
     * @param dims The new dimensions for the view.
     * @param strides The new strides for the view.
     * @param offsets The offsets for the view.
     */
    template <Container Dim, Container Stride, Container Offset>
    RuntimeTensorView(RuntimeTensorView<T> const &other, Dim const &dims, Stride const &strides, Offset const &offsets)
        : _impl(const_cast<Pointer>(other.data(offsets)), dims, strides), _storage_ref{other.storage()} {}

    /**
     * @brief Creates a view of a tensor with compile-time rank.
     *
     * @param copy The tensor to view.
     */
    template <size_t Rank>
    RuntimeTensorView(TensorView<T, Rank> const &copy) : _impl(copy.impl()), _storage_ref{copy.storage()} {}

    /**
     * @brief Creates a view of a tensor with compile-time rank.
     *
     * @param copy The tensor to view.
     */
    template <size_t Rank, typename Alloc>
    RuntimeTensorView(GeneralTensor<T, Rank, Alloc> const &copy) : _impl(copy.impl()), _storage_ref{copy.storage()} {}

    /**
     * @brief Creates a view around an implementation.
     */
    RuntimeTensorView(detail::TensorImpl<T> const &impl) : _impl(impl) {}

    /**
     * @brief Creates a view around an implementation, holding @p storage alive.
     *
     * The slicing helpers use this form: an impl on its own carries a bare
     * pointer into somebody else's buffer, so a view built from one has no way
     * to keep that buffer alive. Passing the parent's storage block along makes
     * the view self-sufficient, which is what lets a sliced-then-orphaned view
     * still be read (and still be a valid graph operand) after the tensor it
     * came from is gone.
     */
    RuntimeTensorView(detail::TensorImpl<T> const &impl, std::shared_ptr<detail::StorageBase> storage)
        : _impl(impl), _storage_ref(std::move(storage)) {}

    // HIP clang doesn't like it when this is defaulted.
    virtual ~RuntimeTensorView() = default;

    /**
     * @brief Set all the entries in the tensor to zero.
     */
    virtual void zero() { detail::copy_to(T{0.0}, _impl); }

    /**
     * @brief Fill the tensor with the specified value.
     *
     * @param val The value to fill the tensor with.
     */
    virtual void set_all(T val) { detail::copy_to(val, _impl); }

    /**
     * @brief Return a pointer to the beginning of the data.
     */
    [[nodiscard]] Pointer data() { return _impl.data(); }

    /**
     * @brief Return a pointer to the beginning of the data.
     */
    [[nodiscard]] ConstPointer data() const { return _impl.data(); }

    /**
     * @brief Return a pointer to the data starting at the given index.
     */
    template <Container Storage>
    [[nodiscard]] Pointer data(Storage const &index) {
        return _impl.data(index);
    }

    /**
     * @brief Return a pointer to the data starting at the given index.
     */
    template <Container Storage>
    [[nodiscard]] ConstPointer data(Storage const &index) const {
        return _impl.data(index);
    }

    Reference operator()() { return *_impl.data(); }

    ConstReference operator()() const { return *_impl.data(); }

    /**
     * @brief Subscript into the tensor.
     *
     * This version checks for negative values and does bounds checking.
     *
     * @param index The index to use for subscripting.
     */
    template <Container Storage>
        requires(!std::is_base_of_v<Range, typename Storage::value_type> && !std::is_base_of_v<Range, Storage>)
    Reference operator()(Storage const &index) {
        return _impl.subscript(index);
    }

    /**
     * @brief Subscript into the tensor.
     *
     * This version checks for negative values and does bounds checking.
     *
     * @param index The index to use for subscripting.
     */
    template <Container Storage>
        requires(!std::is_base_of_v<Range, typename Storage::value_type> && !std::is_base_of_v<Range, Storage>)
    ConstReference operator()(Storage const &index) const {
        return _impl.subscript(index);
    }

    /**
     * @brief Subscript into the tensor.
     *
     * This version checks for negative values and does bounds checking.
     *
     * @param index The index to use for subscripting.
     */
    template <Container Storage>
        requires(std::is_base_of_v<Range, typename Storage::value_type>)
    RuntimeTensorView<T> operator()(Storage const &index) {
        return RuntimeTensorView<T>(_impl.subscript(index), _storage_ref);
    }

    /**
     * @brief Subscript into the tensor.
     *
     * This version checks for negative values and does bounds checking.
     *
     * @param index The index to use for subscripting.
     */
    template <Container Storage>
        requires(std::is_base_of_v<Range, typename Storage::value_type>)
    RuntimeTensorView<T> const operator()(Storage const &index) const {
        return RuntimeTensorView<T>(_impl.subscript(index), _storage_ref);
    }

    /**
     * @brief Get the data starting at the given index.
     *
     * @param args The indices for the starting point.
     */
    template <std::integral... Args>
    [[nodiscard]] Pointer data(Args &&...args) {
        _impl.data(std::forward<Args>(args)...);
    }

    /**
     * @brief Get the data starting at the given index.
     *
     * @param args The indices for the starting point.
     */
    template <std::integral... Args>
    [[nodiscard]] ConstPointer data(Args &&...args) const {
        _impl.data(std::forward<Args>(args)...);
    }

    /**
     * @brief Get the data starting at the given index.
     *
     * @param args The indices for the starting point.
     */
    template <std::integral... Args>
    [[nodiscard]] Pointer data(Args const &...args) {
        _impl.data(args...);
    }

    /**
     * @brief Get the data starting at the given index.
     *
     * @param args The indices for the starting point.
     */
    template <std::integral... Args>
    [[nodiscard]] ConstPointer data(Args const &...args) const {
        _impl.data(args...);
    }

    /**
     * @brief Subscript into the tensor.
     *
     * If there aren't enough indices, an error will be thrown. This version checks for negative indices and does bounds checking.
     *
     * @param args The indices to use for the subscript.
     */
    template <std::integral... Args>
    Reference operator()(Args const &...args) {
        return _impl.subscript(args...);
    }

    /**
     * @brief Subscript into the tensor.
     *
     * If there aren't enough indices, an error will be thrown. This version checks for negative indices and does bounds checking.
     *
     * @param args The indices to use for the subscript.
     */
    template <std::integral... Args>
    ConstReference operator()(Args const &...args) const {
        return _impl.subscript(args...);
    }

    /**
     * @brief Create a view with the given parameters.
     *
     * @param args The indices for the subscript. Can contain Range and All.
     */
    template <typename... Args>
        requires requires {
            requires(std::is_same_v<Range, Args> || ... || false) || (std::is_same_v<AllT, Args> || ... || false);
            requires !(std::is_integral_v<Args> && ... && true);
        }
    RuntimeTensorView<T> const operator()(Args const &...args) const {
        return RuntimeTensorView<T>(_impl.subscript(args...), _storage_ref);
    }

    /**
     * @brief Create a view with the given parameters.
     *
     * @param args The indices for the subscript. Can contain Range and All.
     */
    template <typename... Args>
        requires requires {
            requires(std::is_same_v<Range, Args> || ... || false) || (std::is_same_v<AllT, Args> || ... || false);
            requires !(std::is_integral_v<Args> && ... && true);
        }
    RuntimeTensorView<T> operator()(Args const &...args) {
        return _impl.subscript(args...);
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther, size_t Rank>
    RuntimeTensorView<T> &operator=(Tensor<TOther, Rank> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther, size_t Rank>
    RuntimeTensorView<T> &operator=(TensorView<TOther, Rank> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    virtual RuntimeTensorView<T> &operator=(RuntimeTensor<T> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    virtual RuntimeTensorView<T> &operator=(BufferRuntimeTensor<T> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    template <typename Alloc>
    RuntimeTensorView<T> &operator=(GeneralRuntimeTensor<T, Alloc> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    RuntimeTensorView<T> &operator=(RuntimeTensorView<T> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther, typename Alloc>
    RuntimeTensorView<T> &operator=(GeneralRuntimeTensor<TOther, Alloc> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Copy data from one tensor into this tensor.
     *
     * @param other The tensor to copy from.
     */
    template <typename TOther>
    RuntimeTensorView<T> &operator=(RuntimeTensorView<TOther> const &other) {
        detail::copy_to(other.impl(), _impl);

        return *this;
    }

    /**
     * @brief Fill the tensor with the given value.
     *
     * @param value The value to fill the tensor with.
     */
    virtual RuntimeTensorView<T> &operator=(T value) {
        set_all(value);
        return *this;
    }

    template <typename TOther>
    RuntimeTensorView<T> &operator+=(TOther const &b) {
        detail::add_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
    RuntimeTensorView<T> &operator-=(TOther const &b) {
        detail::sub_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
    RuntimeTensorView<T> &operator*=(TOther const &b) {
        detail::mult_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
    RuntimeTensorView<T> &operator/=(TOther const &b) {
        detail::div_assign(b, _impl);

        return *this;
    }

    template <typename TOther>
        requires requires(TOther t) {
            { t.impl() };
        }
    RuntimeTensorView<T> &operator+=(TOther const &b) {
        detail::add_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires requires(TOther t) {
            { t.impl() };
        }
    RuntimeTensorView<T> &operator-=(TOther const &b) {
        detail::sub_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires requires(TOther t) {
            { t.impl() };
        }
    RuntimeTensorView<T> &operator*=(TOther const &b) {
        detail::mult_assign(b.impl(), _impl);

        return *this;
    }

    template <typename TOther>
        requires requires(TOther t) {
            { t.impl() };
        }
    RuntimeTensorView<T> &operator/=(TOther const &b) {
        detail::div_assign(b.impl(), _impl);

        return *this;
    }

    template <size_t Rank>
    operator TensorView<T, Rank>() {
        if (rank() != Rank) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Can not convert a rank-{} RuntimeTensorView into a rank-{} TensorView!", rank(), Rank);
        }

        return TensorView<T, Rank>(_impl, _storage_ref);
    }

    template <size_t Rank>
    operator TensorView<T, Rank>() const {
        if (rank() != Rank) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Can not convert a rank-{} RuntimeTensorView into a rank-{} TensorView!", rank(), Rank);
        }

        return TensorView<T, Rank>(_impl, _storage_ref);
    }

    template <size_t Rank, typename Alloc>
    operator GeneralTensor<T, Rank, Alloc>() const {
        if (rank() != Rank) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Can not convert a rank-{} RuntimeTensorView into a rank-{} TensorView!", rank(), Rank);
        }

        return TensorView<T, Rank>(_impl, _storage_ref);
    }

    /**
     * @brief Get the length of the tensor along the given axis.
     *
     * @param d The axis to query. Negative indices will be wrapped around.
     */
    [[nodiscard]] APIARY_EXPOSE virtual auto dim(int d) const -> size_t { return _impl.dim(d); }

    /**
     * @brief Gets the dimensions of the tensor.
     */
    [[nodiscard]] virtual auto dims() const noexcept -> ShapeVector<size_t> { return _impl.dims(); }

    /**
     * @brief Gets the stride of the tensor along the given axis.
     *
     * @param d The axis to query. Negative indices will be wrapped around.
     */
    [[nodiscard]] APIARY_EXPOSE virtual auto stride(int d) const -> size_t { return _impl.stride(d); }

    /**
     * @brief Gets the strides of the tensor.
     */
    [[nodiscard]] virtual auto strides() const noexcept -> ShapeVector<size_t> { return _impl.strides(); }

    /**
     * @brief Gets the rank-1 view of the tensor.
     *
     * This does not work well for tensor views due to the variation in strides.
     */
    [[nodiscard]] virtual auto to_rank_1_view() const -> RuntimeTensorView<T> {
        std::vector<size_t> dim{_impl.size()};

        return RuntimeTensorView<T>{*this, dim};
    }

    /**
     * @brief Returns the linear size of the tensor.
     */
    [[nodiscard]] APIARY_EXPOSE APIARY_GETTER("size") virtual auto size() const noexcept -> size_t { return _impl.size(); }

    /**
     * @brief Checks whether the tensor sees all of the underlying data.
     */
    [[nodiscard]] virtual bool full_view_of_underlying() const noexcept { return _impl.is_contiguous(); }

    /**
     * @brief Returns the name of the tensor.
     */
    [[nodiscard]] virtual std::string const &name() const { return _name; };

    /**
     * @brief Sets the name of the tensor.
     *
     * @param new_name The new name for the tensor.
     */
    virtual void set_name(std::string const &new_name) { _name = new_name; };

    /**
     * @brief Gets the rank of the tensor.
     */
    [[nodiscard]] APIARY_EXPOSE virtual size_t rank() const noexcept { return _impl.rank(); }

    /**
     * @brief Read a single element by full integer index.
     *
     * Pure-C++ entry point used by the codegen index protocol.
     */
    T at_element(std::vector<std::int64_t> const &idx) const { return _impl.subscript(idx); }

    /**
     * @brief Slice this view, producing a nested RuntimeTensorView.
     *
     * Pure-C++ entry point used by the codegen index protocol for
     * slice/partial-tuple subscript. Mirrors RuntimeTensor::at_view: ``Index``
     * specs collapse an axis, ``Range`` re-strides it, ``Full`` keeps it. The
     * new view composes onto this view's own strides/offset (the view-of-view
     * constructor resolves the base pointer via ``this->data(offsets)``), so
     * slicing a view behaves exactly like slicing a full tensor.
     */
    RuntimeTensorView<T> at_view(std::vector<einsums::SliceSpec> const &specs) const {
        std::size_t const r = _impl.rank();
        if (specs.size() != r) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "at_view: spec count {} does not match view rank {}", specs.size(), r);
        }
        std::vector<std::size_t> view_dims;
        std::vector<std::size_t> view_strides;
        std::vector<std::size_t> offsets(r, 0);
        view_dims.reserve(r);
        view_strides.reserve(r);
        for (std::size_t i = 0; i < r; ++i) {
            auto const &s = specs[i];
            switch (s.kind) {
            case einsums::SliceSpec::Kind::Index:
                offsets[i] = static_cast<std::size_t>(s.index);
                break;
            case einsums::SliceSpec::Kind::Range: {
                // A view's strides are unsigned, so it cannot walk an axis backwards.
                // Reject a negative step rather than return an empty view.
                if (s.step < 0) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "at_view: axis {} has step {}; negative slice steps are not supported",
                                            i, s.step);
                }
                offsets[i]              = static_cast<std::size_t>(s.start);
                std::int64_t const span = s.stop - s.start;
                std::int64_t const step = s.step != 0 ? s.step : 1;
                std::int64_t const n    = step > 0 ? (span + step - 1) / step : 0;
                view_dims.push_back(static_cast<std::size_t>(n < 0 ? 0 : n));
                view_strides.push_back(_impl.stride(i) * static_cast<std::size_t>(step));
                break;
            }
            case einsums::SliceSpec::Kind::Full:
                offsets[i] = 0;
                view_dims.push_back(_impl.dim(i));
                view_strides.push_back(_impl.stride(i));
                break;
            }
        }
        return RuntimeTensorView<T>(*this, view_dims, view_strides, offsets);
    }

    /**
     * @brief Write a single element by full integer index.
     */
    void set_element(std::vector<std::int64_t> const &idx, T value) { _impl.subscript(idx) = value; }

    /**
     * @brief Gets the implementation details.
     */
    [[nodiscard]] virtual detail::TensorImpl<T> &impl() { return _impl; }

    [[nodiscard]] virtual detail::TensorImpl<T> const &impl() const { return _impl; }

    [[nodiscard]] bool is_row_major() const { return _impl.is_row_major(); }

    [[nodiscard]] bool is_column_major() const { return _impl.is_column_major(); }

    // Zero-copy reversed-axis view, Python's ``.T``. KEEP_ALIVE(0,1) ties storage.
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> transpose_view() {
        return RuntimeTensorView<T>(_impl.transpose_view(), _storage_ref);
    }

    [[nodiscard]] RuntimeTensorView<T> const transpose_view() const { return RuntimeTensorView<T>(_impl.transpose_view(), _storage_ref); }

    // Zero-copy view, axis i taking parent axis perm[i]; eager ``.transpose(axes)``. KEEP_ALIVE(0,1).
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> permute_view(std::vector<size_t> const &perm) {
        return RuntimeTensorView<T>(_impl.permute_view(perm), _storage_ref);
    }

    // Zero-copy reshape; throws rather than copying when the strides do not allow it. KEEP_ALIVE(0,1).
    [[nodiscard]] APIARY_EXPOSE APIARY_KEEP_ALIVE(0, 1) RuntimeTensorView<T> reshape_view(std::vector<size_t> const &new_dims) {
        return RuntimeTensorView<T>(_impl.reshape_view(new_dims), _storage_ref);
    }

    [[nodiscard]] RuntimeTensorView<T> const reshape_view(std::vector<size_t> const &new_dims) const {
        return RuntimeTensorView<T>(_impl.reshape_view(new_dims), _storage_ref);
    }

    // Whether reshape_view would succeed, for callers that have a fallback.
    [[nodiscard]] APIARY_EXPOSE bool reshapable_as_view(std::vector<size_t> const &new_dims) const {
        return _impl.reshapable_as_view(new_dims);
    }

    [[nodiscard]] RuntimeTensorView<T> to_row_major() { return RuntimeTensorView<T>(_impl.to_row_major(), _storage_ref); }

    [[nodiscard]] RuntimeTensorView<T> const to_row_major() const { return RuntimeTensorView<T>(_impl.to_row_major(), _storage_ref); }

    [[nodiscard]] RuntimeTensorView<T> to_column_major() { return RuntimeTensorView<T>(_impl.to_column_major(), _storage_ref); }

    [[nodiscard]] RuntimeTensorView<T> const to_column_major() const { return RuntimeTensorView<T>(_impl.to_column_major(), _storage_ref); }

    template <std::integral... MultiIndex>
    [[nodiscard]] RuntimeTensorView<T> tie_indices(MultiIndex &&...index) {
        return RuntimeTensorView<T>(_impl.tie_indices(std::forward<MultiIndex>(index)...), _storage_ref);
    }

    template <std::integral... MultiIndex>
    [[nodiscard]] RuntimeTensorView<T> const tie_indices(MultiIndex &&...index) const {
        return RuntimeTensorView<T>(_impl.tie_indices(std::forward<MultiIndex>(index)...), _storage_ref);
    }

    /**
     * @brief Liveness token for graph-capture safety.
     *
     * ``TensorHandle::make_handle`` captures a ``std::weak_ptr`` to this so the
     * executor's validator can detect a destroyed view via ``.expired()`` WITHOUT
     * dereferencing possibly-freed memory. Mirrors
     * @ref GeneralRuntimeTensor::liveness_token. Without it, a view captured as a
     * temporary (e.g. ``cg::dot(res, t.permute_view(...), b)``) and then
     * garbage-collected before ``Graph::execute()`` would fall through to a
     * ``name()`` read on freed storage -- a use-after-free; with it the executor
     * instead reports the view cleanly as destroyed.
     */
    [[nodiscard]] std::weak_ptr<void> liveness_token() const {
        if (!_life_token) {
            _life_token = std::make_shared<char>();
        }
        return _life_token;
    }

    /// The storage block of the tensor this view was sliced from, or null when
    /// the view was built from a bare @c TensorImpl and has none.
    [[nodiscard]] std::shared_ptr<detail::StorageBase> const &storage() const noexcept { return _storage_ref; }

    /// A second view over the same region, holding the same parent storage.
    ///
    /// A plain copy, for the interface ``Graph::adopt_operand`` uses on owning tensors.
    [[nodiscard]] RuntimeTensorView shallow_alias() const { return *this; }

  protected:
    /**
     * @property _name
     *
     * @brief The name of the tensor.
     */
    std::string _name{"(unnamed view)"};

    detail::TensorImpl<T> _impl{};

    /// Keeps the parent's storage alive; null for views built from a bare @c TensorImpl.
    std::shared_ptr<detail::StorageBase> _storage_ref;

    /// @see liveness_token(). Lazily created; destroyed with the view so the
    /// graph-capture validator's weak_ptr observes the destruction.
    mutable std::shared_ptr<void> _life_token;
};

template <einsums::FileOrOStream Output, einsums::TensorConcept AType>
    requires requires {
        requires einsums::BasicTensorConcept<AType> || !einsums::AlgebraTensorConcept<AType>;
        requires !einsums::RankTensorConcept<AType>;
    }
void fprintln(Output &fp, AType const &A, einsums::TensorPrintOptions options = {}) {
    using namespace einsums;
    using T          = typename AType::ValueType;
    std::size_t Rank = A.rank();

    fprintln(fp, "Name: {}", A.name());
    {
        print::Indent const indent{};

        if constexpr (!TensorViewConcept<AType>)
            fprintln(fp, "Type: In Core Tensor");
        else
            fprintln(fp, "Type: In Core Tensor View");
    }
    fprintln(fp, A.impl(), options);
}

template <einsums::TensorConcept AType>
    requires requires {
        requires einsums::BasicTensorConcept<AType> || !einsums::AlgebraTensorConcept<AType>;
        requires !einsums::RankTensorConcept<AType>;
    }
void println(AType const &A, einsums::TensorPrintOptions options = {}) {
    fprintln(std::cout, A, options);
}

#if !defined(EINSUMS_WINDOWS)
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<float, std::allocator<float>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<double, std::allocator<double>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>;

extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<float, BufferAllocator<float>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<double, BufferAllocator<double>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<std::complex<float>, BufferAllocator<std::complex<float>>>;
extern template struct EINSUMS_EXPORT GeneralRuntimeTensor<std::complex<double>, BufferAllocator<std::complex<double>>>;

// gpu::DeviceAllocator variants are implicitly instantiated where used.
// See TensorDefs.cpp for rationale; this mirrors GeneralTensor's pattern.

extern template struct EINSUMS_EXPORT RuntimeTensorView<float>;
extern template struct EINSUMS_EXPORT RuntimeTensorView<double>;
extern template struct EINSUMS_EXPORT RuntimeTensorView<std::complex<float>>;
extern template struct EINSUMS_EXPORT RuntimeTensorView<std::complex<double>>;
#endif
EINSUMS_NAMESPACE_END()
