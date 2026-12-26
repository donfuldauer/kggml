// The OpenCL entry points ggml-opencl calls, without a device (see stub_opencl.hpp). Buffers are host memory; programs
// and events are reference-free tokens; a dispatch only checks who set its arguments.
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_2_0_APIS
#include "stub_opencl.hpp"

#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

struct _cl_platform_id {
    int unused = 0;
};
struct _cl_device_id {
    int unused = 0;
};
struct _cl_context {
    int unused = 0;
};
struct _cl_command_queue {
    int unused = 0;
};
struct _cl_program {
    int unused = 0;
};
struct _cl_event {
    int unused = 0;
};
struct _cl_mem {
    std::shared_ptr<std::vector<unsigned char>> storage; // shared with the sub-buffers cut from it
    size_t offset = 0;
};
struct _cl_kernel {
    // The thread whose arguments are pending (set, not dispatched yet); empty when none are.
    std::atomic<std::thread::id> setting{};
    // Plain memory on purpose, like a driver's: ThreadSanitizer reports two threads setting arguments unordered.
    std::array<size_t, 128> argument_sizes{};
};

namespace {

_cl_platform_id g_platform;
_cl_device_id g_device;
_cl_context g_context;
_cl_command_queue g_queue;
_cl_program g_program;
_cl_event g_event;

std::atomic<int> g_queues{0};
std::atomic<int> g_argsort_kernels{0};
std::atomic<int> g_dispatches{0};
std::atomic<int> g_mixed_arguments{0};

void set_error(cl_int * out, cl_int value) {
    if (out != nullptr) *out = value;
}

void set_event(cl_event * out) {
    if (out != nullptr) *out = &g_event;
}

cl_int answer(const void * value, size_t value_size, size_t size, void * out, size_t * size_out) {
    if (size_out != nullptr) *size_out = value_size;
    if (out == nullptr) return CL_SUCCESS;
    if (size < value_size) return CL_INVALID_VALUE;
    std::memcpy(out, value, value_size);
    return CL_SUCCESS;
}

cl_int answer(std::string_view text, size_t size, void * out, size_t * size_out) {
    const std::string terminated(text);
    return answer(terminated.c_str(), terminated.size() + 1, size, out, size_out);
}

template <typename T>
cl_int answer_value(T value, size_t size, void * out, size_t * size_out) {
    return answer(&value, sizeof(value), size, out, size_out);
}

unsigned char * bytes(cl_mem mem, size_t offset) {
    return mem->storage->data() + mem->offset + offset;
}

cl_mem new_buffer(size_t size, cl_int * err) {
    set_error(err, CL_SUCCESS);
    return new _cl_mem{std::make_shared<std::vector<unsigned char>>(size), 0};
}

} // namespace

stub_opencl::Counters stub_opencl::counters() noexcept {
    return {g_queues.load(), g_argsort_kernels.load(), g_dispatches.load(), g_mixed_arguments.load()};
}

extern "C" {

// --- platform and device ---

cl_int clGetPlatformIDs(cl_uint count, cl_platform_id * platforms, cl_uint * count_out) {
    if (platforms != nullptr && count > 0) platforms[0] = &g_platform;
    if (count_out != nullptr) *count_out = 1;
    return CL_SUCCESS;
}

cl_int clGetPlatformInfo(cl_platform_id, cl_platform_info name, size_t size, void * out, size_t * size_out) {
    return answer(name == CL_PLATFORM_VERSION ? "OpenCL 3.0 stub" : "Kggml stub", size, out, size_out);
}

cl_int clGetDeviceIDs(cl_platform_id, cl_device_type, cl_uint count, cl_device_id * devices, cl_uint * count_out) {
    if (devices != nullptr && count > 0) devices[0] = &g_device;
    if (count_out != nullptr) *count_out = 1;
    return CL_SUCCESS;
}

cl_int clGetDeviceInfo(cl_device_id, cl_device_info name, size_t size, void * out, size_t * size_out) {
    constexpr size_t kMiB = size_t{1024} * 1024;
    switch (name) {
        case CL_DEVICE_NAME: return answer("QUALCOMM Adreno(TM)", size, out, size_out);
        case CL_DEVICE_VERSION: return answer("OpenCL 3.0 Adreno(TM) 750", size, out, size_out);
        case CL_DEVICE_OPENCL_C_VERSION: return answer("OpenCL C 3.0 Adreno(TM) 750", size, out, size_out);
        case CL_DRIVER_VERSION: return answer("OpenCL 3.0 stub Compiler E031.47.18.00", size, out, size_out);
        case CL_DEVICE_EXTENSIONS: return answer("cl_khr_fp16 cl_khr_subgroups", size, out, size_out);
        case CL_DEVICE_TYPE: return answer_value<cl_device_type>(CL_DEVICE_TYPE_GPU, size, out, size_out);
        case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return answer_value<cl_uint>(1024, size, out, size_out);
        case CL_DEVICE_MAX_COMPUTE_UNITS: return answer_value<cl_uint>(6, size, out, size_out);
        case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: return answer_value<cl_bool>(CL_TRUE, size, out, size_out);
        case CL_DEVICE_SVM_CAPABILITIES: return answer_value<cl_device_svm_capabilities>(0, size, out, size_out);
        case CL_DEVICE_LOCAL_MEM_SIZE: return answer_value<cl_ulong>(32768, size, out, size_out);
        case CL_DEVICE_GLOBAL_MEM_SIZE: return answer_value<cl_ulong>(4096 * kMiB, size, out, size_out);
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return answer_value<cl_ulong>(16 * kMiB, size, out, size_out);
        case CL_DEVICE_MAX_WORK_GROUP_SIZE: return answer_value<size_t>(1024, size, out, size_out);
        case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: return answer_value<size_t>(134217728, size, out, size_out);
        case CL_DEVICE_IMAGE2D_MAX_WIDTH:
        case CL_DEVICE_IMAGE2D_MAX_HEIGHT:
        case CL_DEVICE_IMAGE3D_MAX_WIDTH:
        case CL_DEVICE_IMAGE3D_MAX_HEIGHT:
        case CL_DEVICE_IMAGE3D_MAX_DEPTH: return answer_value<size_t>(16384, size, out, size_out);
        default: return CL_INVALID_VALUE; // the backend falls back, or its CL_CHECK names the missing query
    }
}

cl_context clCreateContext(const cl_context_properties *, cl_uint, const cl_device_id *,
                           void(CL_CALLBACK *)(const char *, const void *, size_t, void *), void *, cl_int * err) {
    set_error(err, CL_SUCCESS);
    return &g_context;
}

cl_command_queue clCreateCommandQueue(cl_context, cl_device_id, cl_command_queue_properties, cl_int * err) {
    g_queues.fetch_add(1);
    set_error(err, CL_SUCCESS);
    return &g_queue;
}

// --- programs and kernels ---

cl_program clCreateProgramWithSource(cl_context, cl_uint, const char **, const size_t *, cl_int * err) {
    set_error(err, CL_SUCCESS);
    return &g_program;
}

cl_program clCreateProgramWithBinary(cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **,
                                     cl_int *, cl_int * err) {
    set_error(err, CL_INVALID_BINARY);
    return nullptr;
}

cl_int clBuildProgram(cl_program, cl_uint, const cl_device_id *, const char *, void(CL_CALLBACK *)(cl_program, void *),
                      void *) {
    return CL_SUCCESS;
}

cl_int clGetProgramInfo(cl_program, cl_program_info, size_t, void *, size_t *) {
    return CL_INVALID_VALUE;
}

cl_int clGetProgramBuildInfo(cl_program, cl_device_id, cl_program_build_info, size_t size, void * out,
                             size_t * size_out) {
    return answer("", size, out, size_out);
}

cl_int clReleaseProgram(cl_program) {
    return CL_SUCCESS;
}

cl_kernel clCreateKernel(cl_program, const char * name, cl_int * err) {
    if (std::string_view(name) == "kernel_argsort_f32_i32") g_argsort_kernels.fetch_add(1);
    set_error(err, CL_SUCCESS);
    return new _cl_kernel;
}

cl_int clReleaseKernel(cl_kernel kernel) {
    delete kernel;
    return CL_SUCCESS;
}

cl_int clGetKernelInfo(cl_kernel, cl_kernel_info, size_t size, void * out, size_t * size_out) {
    return answer("stub", size, out, size_out);
}

cl_int clGetKernelWorkGroupInfo(cl_kernel, cl_device_id, cl_kernel_work_group_info name, size_t size, void * out,
                                size_t * size_out) {
    if (name == CL_KERNEL_WORK_GROUP_SIZE) return answer_value<size_t>(1024, size, out, size_out);
    return answer_value<cl_ulong>(0, size, out, size_out);
}

cl_int clGetKernelSubGroupInfo(cl_kernel, cl_device_id, cl_kernel_sub_group_info, size_t, const void *, size_t size,
                               void * out, size_t * size_out) {
    return answer_value<size_t>(64, size, out, size_out);
}

cl_int clSetKernelArg(cl_kernel kernel, cl_uint index, size_t size, const void *) {
    const std::thread::id self = std::this_thread::get_id();
    const std::thread::id before = kernel->setting.exchange(self, std::memory_order_relaxed);
    if (before != std::thread::id{} && before != self) g_mixed_arguments.fetch_add(1, std::memory_order_relaxed);
    kernel->argument_sizes.at(index) = size;
    if (index == 0) std::this_thread::yield(); // widen the window another thread would race in
    return CL_SUCCESS;
}

cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel kernel, cl_uint, const size_t *, const size_t *,
                              const size_t *, cl_uint, const cl_event *, cl_event * event) {
    const std::thread::id before = kernel->setting.exchange(std::thread::id{}, std::memory_order_relaxed);
    if (before != std::thread::id{} && before != std::this_thread::get_id()) {
        g_mixed_arguments.fetch_add(1, std::memory_order_relaxed);
    }
    g_dispatches.fetch_add(1, std::memory_order_relaxed);
    set_event(event);
    return CL_SUCCESS;
}

// --- memory ---

cl_mem clCreateBuffer(cl_context, cl_mem_flags, size_t size, void *, cl_int * err) {
    return new_buffer(size, err);
}

cl_mem clCreateBufferWithProperties(cl_context, const cl_mem_properties *, cl_mem_flags, size_t size, void *,
                                    cl_int * err) {
    return new_buffer(size, err);
}

cl_mem clCreateSubBuffer(cl_mem parent, cl_mem_flags, cl_buffer_create_type, const void * info, cl_int * err) {
    const auto * region = static_cast<const cl_buffer_region *>(info);
    if (parent->offset + region->origin + region->size > parent->storage->size()) {
        set_error(err, CL_INVALID_VALUE);
        return nullptr;
    }
    set_error(err, CL_SUCCESS);
    return new _cl_mem{parent->storage, parent->offset + region->origin};
}

cl_mem clCreateImage(cl_context, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int * err) {
    return new_buffer(1, err); // never read: no kernel runs
}

cl_int clReleaseMemObject(cl_mem mem) {
    delete mem;
    return CL_SUCCESS;
}

// --- commands: complete at once ---

cl_int clEnqueueReadBuffer(cl_command_queue, cl_mem mem, cl_bool, size_t offset, size_t size, void * out, cl_uint,
                           const cl_event *, cl_event * event) {
    std::memcpy(out, bytes(mem, offset), size);
    set_event(event);
    return CL_SUCCESS;
}

cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem mem, cl_bool, size_t offset, size_t size, const void * in, cl_uint,
                            const cl_event *, cl_event * event) {
    std::memcpy(bytes(mem, offset), in, size);
    set_event(event);
    return CL_SUCCESS;
}

cl_int clEnqueueCopyBuffer(cl_command_queue, cl_mem from, cl_mem to, size_t from_offset, size_t to_offset, size_t size,
                           cl_uint, const cl_event *, cl_event * event) {
    std::memmove(bytes(to, to_offset), bytes(from, from_offset), size);
    set_event(event);
    return CL_SUCCESS;
}

cl_int clEnqueueFillBuffer(cl_command_queue, cl_mem mem, const void * pattern, size_t pattern_size, size_t offset,
                           size_t size, cl_uint, const cl_event *, cl_event * event) {
    for (size_t at = 0; at < size; at += pattern_size) {
        std::memcpy(bytes(mem, offset + at), pattern, std::min(pattern_size, size - at));
    }
    set_event(event);
    return CL_SUCCESS;
}

void * clEnqueueMapBuffer(cl_command_queue, cl_mem mem, cl_bool, cl_map_flags, size_t offset, size_t, cl_uint,
                          const cl_event *, cl_event * event, cl_int * err) {
    set_event(event);
    set_error(err, CL_SUCCESS);
    return bytes(mem, offset);
}

cl_int clEnqueueUnmapMemObject(cl_command_queue, cl_mem, void *, cl_uint, const cl_event *, cl_event * event) {
    set_event(event);
    return CL_SUCCESS;
}

cl_int clEnqueueBarrierWithWaitList(cl_command_queue, cl_uint, const cl_event *, cl_event * event) {
    set_event(event);
    return CL_SUCCESS;
}

cl_int clEnqueueMarkerWithWaitList(cl_command_queue, cl_uint, const cl_event *, cl_event * event) {
    set_event(event);
    return CL_SUCCESS;
}

cl_int clGetEventProfilingInfo(cl_event, cl_profiling_info, size_t size, void * out, size_t * size_out) {
    return answer_value<cl_ulong>(0, size, out, size_out);
}

cl_int clWaitForEvents(cl_uint, const cl_event *) {
    return CL_SUCCESS;
}

cl_int clReleaseEvent(cl_event) {
    return CL_SUCCESS;
}

cl_int clFinish(cl_command_queue) {
    return CL_SUCCESS;
}

cl_int clFlush(cl_command_queue) {
    return CL_SUCCESS;
}

} // extern "C"
