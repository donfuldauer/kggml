// A stub OpenCL library for test_opencl_backend.cpp (#564): one Adreno-like GPU, no kernel ever runs.
//
// It watches the one thing ggml-opencl relies on its callers for: a cl_kernel object keeps the arguments set last,
// whoever set them, so the arguments of one dispatch must not be mixed with another thread's.
#pragma once

namespace stub_opencl {

/// What the backend did with the stub since the process started.
struct Counters {
    int queues = 0;          ///< clCreateCommandQueue calls: one per backend context
    int argsort_kernels = 0; ///< clCreateKernel("kernel_argsort_f32_i32") calls: compiled lazily by supports_op
    int dispatches = 0;      ///< clEnqueueNDRangeKernel calls
    int mixed_arguments = 0; ///< arguments set, or a dispatch made, while another thread was setting the same kernel's
};

[[nodiscard]] Counters counters() noexcept;

} // namespace stub_opencl
