# Kggml patch of the pinned ggml Vulkan backend (src/ggml-vulkan/ggml-vulkan.cpp), applied to a copy in the build tree;
# the ggml submodule itself is never modified. Fixes #157: ggml initializes Vulkan-Hpp's dynamic dispatcher
# (VULKAN_HPP_DEFAULT_DISPATCHER) only with the instance, never with the logical device it creates, so every
# device-level entry point comes from the instance-level vkGetInstanceProcAddr lookup. On Android (seen on Adreno 730)
# that lookup returns null for vkGetBufferDeviceAddress, and the first weight buffer allocation of a device with
# bufferDeviceAddress jumps to address 0 (SIGSEGV in ggml_vk_create_buffer -> device.getBufferAddress).
#
# The patch follows Vulkan-Hpp's documented pattern (init(instance), then init(device)): right after createDevice it
# loads the device-level entry points through vkGetDeviceProcAddr; that also maps vkGetBufferDeviceAddress to the
# KHR alias when only VK_KHR_buffer_device_address provides it. The dispatcher is a process-wide singleton, so this
# happens unconditionally on Android (one GPU) and elsewhere only when the instance-level lookup left
# vkGetBufferDeviceAddress null: on desktops with several GPUs the loader's trampolines dispatch per device, while one
# device's own pointers would be used for every device. If the device still has no vkGetBufferDeviceAddress,
# buffer device addresses are turned off for that device (ggml then skips the BDA-only paths) instead of calling null.
#
# It also marks one lambda [[maybe_unused]] (#197: -Wunused-variable when glslc has no cooperative-matrix support).
#
# Every replacement must match exactly once: if a ggml bump changes this code, configuring fails here instead of
# silently shipping an unpatched module. Drop the patch once upstream ggml initializes the dispatcher with the device.
#
# Use from CMake:   kggml_patch_ggml_vulkan(<ggml-vulkan.cpp> <patched output path>)
# Or as a script:   cmake -DKGGML_VULKAN_SRC=<ggml-vulkan.cpp> -DKGGML_VULKAN_OUT=<output> -P kggml-ggml-vulkan-patch.cmake

function(_kggml_vulkan_replace_once content_var old new label)
    string(FIND "${${content_var}}" "${old}" _first)
    if(_first EQUAL -1)
        message(
            FATAL_ERROR
            "kggml Vulkan patch (#157): '${label}' not found in ggml-vulkan.cpp; ggml changed, update "
            "kggml-runtime-vulkan/native/cmake/kggml-ggml-vulkan-patch.cmake"
        )
    endif()
    string(FIND "${${content_var}}" "${old}" _last REVERSE)
    if(NOT _first EQUAL _last)
        message(FATAL_ERROR "kggml Vulkan patch (#157): '${label}' matches more than once in ggml-vulkan.cpp")
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

function(kggml_patch_ggml_vulkan src out)
    file(READ "${src}" _content)

    _kggml_vulkan_replace_once(_content
"        device->device = device->physical_device.createDevice(device_create_info);
"
"        device->device = device->physical_device.createDevice(device_create_info);

        // kggml #157: load the device-level entry points through vkGetDeviceProcAddr (Vulkan-Hpp: init(instance),
        // then init(device)). The instance-level lookup alone returns null for vkGetBufferDeviceAddress on Android.
        // The dispatcher is process-wide, so elsewhere (desktop, possibly several GPUs) it keeps the loader's
        // device-independent trampolines and only falls back to this device's pointers when the lookup left a gap.
#if defined(__ANDROID__)
        VULKAN_HPP_DEFAULT_DISPATCHER.init(device->device);
#else
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetBufferDeviceAddress == nullptr) {
            VULKAN_HPP_DEFAULT_DISPATCHER.init(device->device);
        }
#endif
        if (device->buffer_device_address && VULKAN_HPP_DEFAULT_DISPATCHER.vkGetBufferDeviceAddress == nullptr) {
            GGML_LOG_WARN(\"ggml_vulkan: %s has no vkGetBufferDeviceAddress, disabling buffer device addresses\\n\",
                          device->name.c_str());
            device->buffer_device_address = false;
        }
"
        "createDevice"
    )

    # kggml #197: add_narrow_n_cm1 is only called from the VK_KHR_cooperative_matrix branch, which is compiled out
    # when glslc lacks coopmat support (GGML_VULKAN_COOPMAT_GLSLC_SUPPORT unset, e.g. the Android NDK build), so clang
    # reports -Wunused-variable for the lambda. [[maybe_unused]] silences exactly that, without a flag on the target.
    _kggml_vulkan_replace_once(_content
"    auto add_narrow_n_cm1 = [&](std::vector<vk_tile_config>& configs, ggml_type type, bool is_id) {"
"    [[maybe_unused]] auto add_narrow_n_cm1 = [&](std::vector<vk_tile_config>& configs, ggml_type type, bool is_id) {"
        "add_narrow_n_cm1"
    )

    # Write only when the content changed, so reconfiguring does not force a rebuild of the (large) backend.
    set(_existing "")
    if(EXISTS "${out}")
        file(READ "${out}" _existing)
    endif()
    if(NOT _existing STREQUAL _content)
        file(WRITE "${out}" "${_content}")
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_VULKAN_SRC OR NOT DEFINED KGGML_VULKAN_OUT)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_VULKAN_SRC=<ggml-vulkan.cpp> -DKGGML_VULKAN_OUT=<out> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_ggml_vulkan("${KGGML_VULKAN_SRC}" "${KGGML_VULKAN_OUT}")
endif()
