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
# The fallback branch logs the device's Vulkan version, driver version and whether VK_KHR_buffer_device_address is
# offered / enabled (#219): seen on Adreno 730 (Galaxy S22+), where the pointer stays null after init(device). The
# likely cause is a device below Vulkan 1.2 (no core entry point) that reports bufferDeviceAddress in its Vulkan 1.2
# feature struct while ggml never enables the KHR extension; the next device log confirms or rules it out.
#
# On the proprietary Qualcomm driver without cooperative-matrix support it keeps quantized matmuls on the small tile
# (#219: the Adreno 730 driver fails to link the medium one, createComputePipeline: ErrorUnknown).
#
# A pipeline whose compilation throws no longer leaves later requests for it waiting forever (#219): the claim is
# released (after freeing what the attempt created), waiters throw, and the next request retries.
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
            "kggml Vulkan patch (#157, #219): '${label}' not found in ggml-vulkan.cpp; ggml changed, update "
            "kggml-runtime-vulkan/native/cmake/kggml-ggml-vulkan-patch.cmake"
        )
    endif()
    string(FIND "${${content_var}}" "${old}" _last REVERSE)
    if(NOT _first EQUAL _last)
        message(FATAL_ERROR "kggml Vulkan patch (#157, #219): '${label}' matches more than once in ggml-vulkan.cpp")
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
            // kggml #219: say why the entry point is missing. Vulkan-Hpp only aliases vkGetBufferDeviceAddress to
            // the KHR entry point when VK_KHR_buffer_device_address is enabled, and a device below Vulkan 1.2 has
            // no core entry point even when its Vulkan 1.2 feature struct reports bufferDeviceAddress.
            bool kggml_bda_offered = false;
            for (const auto & kggml_ext : device->physical_device.enumerateDeviceExtensionProperties()) {
                if (strcmp(kggml_ext.extensionName.data(), \"VK_KHR_buffer_device_address\") == 0) {
                    kggml_bda_offered = true;
                }
            }
            bool kggml_bda_enabled = false;
            for (const char * kggml_ext : device_extensions) {
                if (strcmp(kggml_ext, \"VK_KHR_buffer_device_address\") == 0) {
                    kggml_bda_enabled = true;
                }
            }
            const uint32_t kggml_api = device->properties.apiVersion;
            GGML_LOG_WARN(\"ggml_vulkan: %s has no vkGetBufferDeviceAddress, disabling buffer device addresses \"
                          \"(device Vulkan %u.%u.%u, driver version 0x%08x, VK_KHR_buffer_device_address %s, %s)\\n\",
                          device->name.c_str(), VK_API_VERSION_MAJOR(kggml_api), VK_API_VERSION_MINOR(kggml_api),
                          VK_API_VERSION_PATCH(kggml_api), device->properties.driverVersion,
                          kggml_bda_offered ? \"offered\" : \"not offered\",
                          kggml_bda_enabled ? \"enabled\" : \"not enabled\");
            device->buffer_device_address = false;
        }
"
        "createDevice"
    )

    # kggml #219: the Adreno 730 proprietary driver fails to link ggml's quantized matrix-matrix shader at the medium
    # aligned tile (createComputePipeline: ErrorUnknown for matmul_quant_f32_f16acc_aligned_1 and, with
    # GGML_VK_DISABLE_F16, matmul_quant_f32_aligned_1; the driver logs "Failed to link shaders"). ggml enables only the
    # medium and (without cooperative matrices) small tiles on Qualcomm, so on the proprietary driver without
    # cooperative-matrix support quantized matmuls keep only the small tile. Non-quantized types keep both tiles; a
    # pipeline that still fails makes the engine's load-time warm-up fail, which falls back to the CPU.
    _kggml_vulkan_replace_once(_content
"            case VK_VENDOR_ID_QUALCOMM:
                device->mul_mat_l[i] = false;
                device->mul_mat_m[i] = true;
                device->mul_mat_s[i] = !device->coopmat_support;
                device->mul_mat_id_l[i] = false;
                device->mul_mat_id_m[i] = true;
                device->mul_mat_id_s[i] = !device->coopmat_support;
                break;
"
"            case VK_VENDOR_ID_QUALCOMM: {
                device->mul_mat_l[i] = false;
                device->mul_mat_m[i] = true;
                device->mul_mat_s[i] = !device->coopmat_support;
                device->mul_mat_id_l[i] = false;
                device->mul_mat_id_m[i] = true;
                device->mul_mat_id_s[i] = !device->coopmat_support;
                // kggml #219: the proprietary Adreno driver cannot link the medium quantized matmul tile.
                const bool kggml_small_quant_tile_only = device->driver_id == vk::DriverId::eQualcommProprietary &&
                                                         !device->coopmat_support &&
                                                         ggml_is_quantized(static_cast<ggml_type>(i));
                if (kggml_small_quant_tile_only) {
                    device->mul_mat_m[i] = false;
                    device->mul_mat_id_m[i] = false;
                }
                break;
            }
"
        "Qualcomm matmul tiles"
    )

    # kggml #219: a pipeline whose creation throws (createComputePipeline: ErrorUnknown) stayed compile_pending forever,
    # and the vk_device is cached for the process, so the next request for it (a second load, e.g. after the engine fell
    # back to the CPU and is reinitialized on Vulkan) waited on compile_cv indefinitely. On failure the claim is
    # released and waiters are woken; a waiter whose pipeline is neither compiled nor pending throws instead of
    # sleeping, and a later request claims and retries the compile, which throws again on the same driver.
    _kggml_vulkan_replace_once(_content
"    if (has_claimed_task) {
        auto & task = claimed_task;
        ggml_vk_create_pipeline_func(device, task.pipeline, task.spv_size, task.spv_data,
                                     task.entrypoint, task.parameter_count, task.wg_denoms,
                                     task.specialization_constants, task.disable_robustness,
                                     task.require_full_subgroups, task.required_subgroup_size);
    }
"
"    if (has_claimed_task) {
        auto & task = claimed_task;
        try {
            ggml_vk_create_pipeline_func(device, task.pipeline, task.spv_size, task.spv_data,
                                         task.entrypoint, task.parameter_count, task.wg_denoms,
                                         task.specialization_constants, task.disable_robustness,
                                         task.require_full_subgroups, task.required_subgroup_size);
        } catch (...) {
            // kggml #219: free what the failed attempt created (pipeline, layout, shader module; a retry would
            // overwrite the handles), then release the claim so no request waits forever on a pipeline that failed
            // to compile. The pipeline was not published (all_pipelines, compiled), so nothing else references it.
            if (task.pipeline->pipeline) {
                device->device.destroyPipeline(task.pipeline->pipeline);
                task.pipeline->pipeline = vk::Pipeline{};
            }
            if (task.pipeline->layout) {
                device->device.destroyPipelineLayout(task.pipeline->layout);
                task.pipeline->layout = vk::PipelineLayout{};
            }
            if (task.pipeline->shader_module) {
                device->device.destroyShaderModule(task.pipeline->shader_module);
                task.pipeline->shader_module = vk::ShaderModule{};
            }
            {
                std::lock_guard<std::mutex> kggml_guard(device->compile_mutex);
                task.pipeline->compile_pending = false;
            }
            device->compile_cv.notify_all();
            throw;
        }
    }
"
        "pipeline compile claim"
    )

    _kggml_vulkan_replace_once(_content
"        device->compile_cv.wait(wait_lock, [&] {
            return wait_pipeline->compiled.load();
        });
"
"        device->compile_cv.wait(wait_lock, [&] {
            return wait_pipeline->compiled.load() || !wait_pipeline->compile_pending;
        });
        if (!wait_pipeline->compiled.load()) {
            // kggml #219: the thread compiling it failed (and threw); fail this request too instead of waiting.
            throw std::runtime_error(\"ggml_vulkan: compute pipeline \" + wait_pipeline->name + \" failed to compile\");
        }
"
        "pipeline compile wait"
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
