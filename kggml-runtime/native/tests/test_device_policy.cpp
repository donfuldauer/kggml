// Vulkan and Metal device policy: which GPUs the runtime offers (device_policy.hpp).
#include "device_policy.hpp"

#include <gtest/gtest.h>

#include <cstring>

using kggml::runtime::metal_device_exclusion;
using kggml::runtime::vulkan_device_allowed;

namespace {

TEST(DevicePolicyTest, CommonMobileAndDesktopGpusAreAllowed) {
    for (const char * name :
         {"Adreno (TM) 750", "Mali-G715", "Mali-G925-Immortalis MC12", "Samsung Xclipse 940", "NVIDIA GeForce RTX 4070",
          "AMD Radeon RX 7800 XT (RADV NAVI32)", "llvmpipe (LLVM 17.0.6, 256 bits)", "Intel(R) UHD Graphics 770"}) {
        EXPECT_TRUE(vulkan_device_allowed(name, nullptr)) << name;
    }
}

TEST(DevicePolicyTest, PowerVrIsExcludedByDefault) {
    for (const char * name : {"PowerVR D-Series DXT-48-1536", "PowerVR B-Series BXM-8-256", "powervr rogue GE8320",
                              "Imagination Technologies PowerVR", "IMAGINATION DXT"}) {
        EXPECT_FALSE(vulkan_device_allowed(name, nullptr)) << name;
        EXPECT_FALSE(vulkan_device_allowed(name, "")) << name;
        EXPECT_FALSE(vulkan_device_allowed(name, "0")) << name;
        EXPECT_FALSE(vulkan_device_allowed(name, "yes")) << name;
    }
}

TEST(DevicePolicyTest, OptInKeepsPowerVr) {
    EXPECT_TRUE(vulkan_device_allowed("PowerVR D-Series DXT-48-1536", "1"));
}

TEST(DevicePolicyTest, MissingDescriptionIsAllowed) {
    EXPECT_TRUE(vulkan_device_allowed(nullptr, nullptr));
    EXPECT_TRUE(vulkan_device_allowed("", nullptr));
}

TEST(DevicePolicyTest, MetalDeviceWithWorkingSetIsAllowed) {
    EXPECT_EQ(nullptr, metal_device_exclusion(false, 5726623744U, nullptr)); // an iPhone's ~5.7 GB
    EXPECT_EQ(nullptr, metal_device_exclusion(false, 1, ""));
}

TEST(DevicePolicyTest, MetalIsExcludedOnTheSimulator) {
    for (const char * allow : {static_cast<const char *>(nullptr), "", "0", "yes"}) {
        const char * why = metal_device_exclusion(true, 0, allow);
        ASSERT_NE(nullptr, why);
        EXPECT_NE(nullptr, std::strstr(why, "simulator")) << why;
        // The simulator is excluded even if a future simulator reports a working set.
        EXPECT_NE(nullptr, metal_device_exclusion(true, 4294967296U, allow));
    }
}

TEST(DevicePolicyTest, MetalDeviceWithoutWorkingSetIsExcluded) {
    const char * why = metal_device_exclusion(false, 0, nullptr);
    ASSERT_NE(nullptr, why);
    EXPECT_NE(nullptr, std::strstr(why, "recommendedMaxWorkingSetSize = 0")) << why;
    EXPECT_NE(nullptr, metal_device_exclusion(false, 0, "0"));
}

TEST(DevicePolicyTest, MetalOptInKeepsExcludedDevices) {
    EXPECT_EQ(nullptr, metal_device_exclusion(true, 0, "1"));
    EXPECT_EQ(nullptr, metal_device_exclusion(false, 0, "1"));
}

} // namespace
