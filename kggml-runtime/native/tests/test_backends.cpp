// Backend capability enumeration.
#include "kggml_runtime.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>

namespace {

class BackendsTest : public ::testing::Test {
protected:
    void SetUp() override { ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK); }
    void TearDown() override { EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK); }
};

TEST_F(BackendsTest, EnumeratesEveryKindInOrderWithCpuAlwaysPresent) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    ASSERT_EQ(count, KGGML_BACKEND_KIND_COUNT);

    for (int32_t i = 0; i < KGGML_BACKEND_KIND_COUNT; ++i) { // == count, asserted above
        EXPECT_EQ(infos[i].kind, i);
        EXPECT_LT(std::strlen(infos[i].name), static_cast<size_t>(KGGML_BACKEND_NAME_MAX));
        EXPECT_GT(std::strlen(infos[i].name), 0u);
        if (!infos[i].compiled) {
            EXPECT_EQ(infos[i].available, 0) << infos[i].name << " cannot be available if not compiled";
        }
    }

    const kggml_backend_info & cpu = infos[KGGML_BACKEND_CPU];
    EXPECT_STREQ(cpu.name, "CPU");
    EXPECT_EQ(cpu.compiled, 1);
    EXPECT_EQ(cpu.available, 1);
    EXPECT_GE(cpu.device_count, 1);

    EXPECT_STREQ(infos[KGGML_BACKEND_METAL].name, "Metal");
    EXPECT_STREQ(infos[KGGML_BACKEND_VULKAN].name, "Vulkan");
    EXPECT_STREQ(infos[KGGML_BACKEND_COREML].name, "CoreML");
    EXPECT_STREQ(infos[KGGML_BACKEND_OPENCL].name, "OpenCL");
    // OpenCL only exists as a registered add-on module (Android); a plain runtime build never has it.
    EXPECT_EQ(infos[KGGML_BACKEND_OPENCL].compiled, 0);
    EXPECT_EQ(infos[KGGML_BACKEND_OPENCL].available, 0);
}

TEST_F(BackendsTest, CompiledFlagsMatchBuildConfiguration) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    EXPECT_EQ(infos[KGGML_BACKEND_METAL].compiled, KGGML_TEST_EXPECT_METAL);
    EXPECT_EQ(infos[KGGML_BACKEND_VULKAN].compiled, KGGML_TEST_EXPECT_VULKAN);
    EXPECT_EQ(infos[KGGML_BACKEND_COREML].compiled, KGGML_TEST_EXPECT_COREML);
    EXPECT_EQ(kggml_runtime_has_coreml(), KGGML_TEST_EXPECT_COREML);
    // CoreML is a pure capability flag: no ggml devices, available iff compiled and Metal is usable (#242).
    EXPECT_EQ(infos[KGGML_BACKEND_COREML].device_count, 0);
    EXPECT_EQ(infos[KGGML_BACKEND_COREML].available,
              KGGML_TEST_EXPECT_COREML != 0 && infos[KGGML_BACKEND_METAL].available != 0 ? 1 : 0);
}

TEST_F(BackendsTest, SizeQueryWithNullBufferReportsRequiredCount) {
    int32_t count = -1;
    EXPECT_EQ(kggml_runtime_get_backends(nullptr, 0, &count), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(count, KGGML_BACKEND_KIND_COUNT);
}

TEST_F(BackendsTest, InsufficientCapacityWritesNothing) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    std::memset(infos, 0xAB, sizeof(infos));
    int32_t count = -1;
    EXPECT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT - 1, &count), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(count, KGGML_BACKEND_KIND_COUNT);
    EXPECT_NE(std::string(kggml_runtime_last_error()).find("capacity"), std::string::npos);

    kggml_backend_info sentinel;
    std::memset(&sentinel, 0xAB, sizeof(sentinel));
    for (const auto & info : infos) {
        EXPECT_EQ(std::memcmp(&info, &sentinel, sizeof(info)), 0) << "buffer must be untouched";
    }
}

TEST_F(BackendsTest, LargerCapacityIsAccepted) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT + 3];
    int32_t count = 0;
    EXPECT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT + 3, &count), KGGML_STATUS_OK);
    EXPECT_EQ(count, KGGML_BACKEND_KIND_COUNT);
}

TEST_F(BackendsTest, NullAndNegativeArgumentsAreRejected) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    EXPECT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_runtime_last_error()).find("out_count"), std::string::npos);
    EXPECT_EQ(kggml_runtime_get_backends(nullptr, 4, &count), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_runtime_get_backends(infos, -1, &count), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(BackendsTest, BackendAvailableMatchesEnumeration) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    for (int32_t kind = 0; kind < KGGML_BACKEND_KIND_COUNT; ++kind) {
        int32_t available = -1;
        ASSERT_EQ(kggml_runtime_backend_available(kind, &available), KGGML_STATUS_OK);
        EXPECT_EQ(available, infos[kind].available) << infos[kind].name;
    }
}

TEST_F(BackendsTest, BackendAvailableRejectsBadArguments) {
    int32_t available = -1;
    EXPECT_EQ(kggml_runtime_backend_available(-1, &available), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_runtime_backend_available(KGGML_BACKEND_KIND_COUNT, &available), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(available, -1);
    EXPECT_EQ(kggml_runtime_backend_available(KGGML_BACKEND_CPU, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

std::string backend_reason(int32_t kind) {
    size_t length = 0;
    EXPECT_EQ(kggml_runtime_copy_backend_reason(kind, nullptr, 0, &length), KGGML_STATUS_BUFFER_TOO_SMALL);
    std::string text(length + 1, '\0');
    EXPECT_EQ(kggml_runtime_copy_backend_reason(kind, text.data(), text.size(), &length), KGGML_STATUS_OK);
    text.resize(length);
    return text;
}

TEST_F(BackendsTest, EveryUnavailableBackendHasAReasonAndEveryAvailableOneHasNone) {
    // #244: the reason the engines report as backendFallbackReason when they fall back from this backend.
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    for (int32_t kind = 0; kind < KGGML_BACKEND_KIND_COUNT; ++kind) {
        const std::string reason = backend_reason(kind);
        if (infos[kind].available != 0) {
            EXPECT_EQ(reason, "") << infos[kind].name;
        } else {
            EXPECT_FALSE(reason.empty()) << infos[kind].name << " is unavailable without a reason";
        }
    }
    EXPECT_EQ(backend_reason(KGGML_BACKEND_CPU), "");
    // A plain runtime build never registers the OpenCL add-on.
    EXPECT_EQ(backend_reason(KGGML_BACKEND_OPENCL), "OpenCL is not available (no kggml-runtime-opencl add-on)");
    if (infos[KGGML_BACKEND_METAL].compiled == 0) {
        EXPECT_EQ(backend_reason(KGGML_BACKEND_METAL), "Metal is not compiled into this kggml runtime");
    }
    if (KGGML_TEST_EXPECT_COREML == 0) {
        EXPECT_EQ(backend_reason(KGGML_BACKEND_COREML), "CoreML is not compiled into this kggml runtime");
    }
}

TEST_F(BackendsTest, BackendReasonFollowsTheCopyBufferContract) {
    const std::string full = backend_reason(KGGML_BACKEND_OPENCL);
    ASSERT_GT(full.size(), 4u);
    char small[4] = {'x', 'x', 'x', 'x'};
    size_t length = 0;
    EXPECT_EQ(kggml_runtime_copy_backend_reason(KGGML_BACKEND_OPENCL, small, sizeof(small), &length),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(length, full.size());
    EXPECT_EQ(std::string(small), full.substr(0, 3));
    EXPECT_EQ(kggml_runtime_copy_backend_reason(KGGML_BACKEND_OPENCL, nullptr, 0, nullptr),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(kggml_runtime_copy_backend_reason(KGGML_BACKEND_OPENCL, nullptr, 8, &length),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_runtime_copy_backend_reason(-1, small, sizeof(small), &length), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_runtime_copy_backend_reason(KGGML_BACKEND_KIND_COUNT, small, sizeof(small), &length),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(BackendsTest, DeviceNamesCountTheGpuDevicesOfEachKind) {
    kggml_backend_info infos[KGGML_BACKEND_KIND_COUNT];
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos, KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    for (int32_t kind = 0; kind < KGGML_BACKEND_KIND_COUNT; ++kind) {
        int32_t devices = -1;
        size_t length = 0;
        const kggml_status probe = kggml_runtime_copy_device_name(kind, 0, nullptr, 0, &length, &devices);
        ASSERT_GE(devices, 0) << infos[kind].name;
        if (kind == KGGML_BACKEND_CPU || kind == KGGML_BACKEND_COREML) {
            EXPECT_EQ(devices, 0) << infos[kind].name;
        } else {
            // Every usable device is counted (the excluded ones too, so this is at least the usable count).
            EXPECT_GE(devices, infos[kind].available != 0 ? 1 : 0) << infos[kind].name;
        }
        if (devices == 0) {
            EXPECT_EQ(probe, KGGML_STATUS_INVALID_ARGUMENT);
            continue;
        }
        EXPECT_EQ(probe, KGGML_STATUS_BUFFER_TOO_SMALL);
        for (int32_t i = 0; i < devices; ++i) {
            std::string name(256, '\0');
            ASSERT_EQ(kggml_runtime_copy_device_name(kind, i, name.data(), name.size(), &length, nullptr),
                      KGGML_STATUS_OK);
            EXPECT_GT(length, 0u) << infos[kind].name << " device " << i;
        }
        EXPECT_EQ(kggml_runtime_copy_device_name(kind, devices, nullptr, 0, &length, nullptr),
                  KGGML_STATUS_INVALID_ARGUMENT);
    }
    int32_t devices = -1;
    EXPECT_EQ(kggml_runtime_copy_device_name(-1, 0, nullptr, 0, nullptr, &devices), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_runtime_copy_device_name(KGGML_BACKEND_VULKAN, -1, nullptr, 0, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(BackendsUninitializedTest, ReasonsAndDeviceNamesRequireInit) {
    ASSERT_EQ(kggml_runtime_ref_count(), 0);
    char buffer[8];
    EXPECT_EQ(kggml_runtime_copy_backend_reason(KGGML_BACKEND_VULKAN, buffer, sizeof(buffer), nullptr),
              KGGML_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(kggml_runtime_copy_device_name(KGGML_BACKEND_VULKAN, 0, buffer, sizeof(buffer), nullptr, nullptr),
              KGGML_STATUS_NOT_INITIALIZED);
}

TEST(RuntimeLogTest, LogNeverFailsAndIgnoresNull) {
    kggml_runtime_log(KGGML_LOG_INFO, "test info line (#244)");
    kggml_runtime_log(KGGML_LOG_WARN, "test warning line (#244)");
    kggml_runtime_log(42, "unknown priority counts as a warning");
    kggml_runtime_log(KGGML_LOG_WARN, nullptr);
    SUCCEED();
}

} // namespace
