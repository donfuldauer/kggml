# The build environment of the Linux desktop natives that ship in the JVM jars (issue #329): Ubuntu 22.04, so they
# need at most glibc 2.35 (scripts/ci/audit-glibc-baseline.sh) whatever image the hosted runner has.
# Built and used by scripts/ci/build-linux-baseline.sh; the base image is pinned by digest.
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

# GCC 12 (not 22.04's default 11) keeps the release hardening flags identical to the other builds
# (_FORTIFY_SOURCE=3 needs GCC 12); the JDK only provides jni.h for the JNI library.
RUN apt-get update -q \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends \
        ca-certificates curl xz-utils git ninja-build python3 python3-pip file binutils \
        gcc-12 g++-12 gcc-12-aarch64-linux-gnu g++-12-aarch64-linux-gnu binutils-aarch64-linux-gnu \
        openjdk-17-jdk-headless libvulkan-dev \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/gcc-12 /usr/local/bin/gcc && ln -sf /usr/bin/gcc-12 /usr/local/bin/cc \
    && ln -sf /usr/bin/g++-12 /usr/local/bin/g++ && ln -sf /usr/bin/g++-12 /usr/local/bin/c++ \
    && ln -sf /usr/bin/aarch64-linux-gnu-gcc-12 /usr/local/bin/aarch64-linux-gnu-gcc \
    && ln -sf /usr/bin/aarch64-linux-gnu-g++-12 /usr/local/bin/aarch64-linux-gnu-g++

# glslc for the desktop Vulkan add-on: 22.04 has no glslc package, so it comes from the pinned LunarG Vulkan SDK, the
# version scripts/ci/setup/windows.ps1 installs (its glslc needs glibc 2.34, and is new enough for ggml's cooperative
# matrix shaders, which the NDK's is not).
ARG VULKAN_SDK_VERSION=1.4.363.1
ARG VULKAN_SDK_SHA256=b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8
RUN curl -fsSL --retry 3 -o /tmp/vulkansdk.tar.xz \
        "https://sdk.lunarg.com/sdk/download/${VULKAN_SDK_VERSION}/linux/vulkansdk-linux-x86_64-${VULKAN_SDK_VERSION}.tar.xz" \
    && echo "${VULKAN_SDK_SHA256}  /tmp/vulkansdk.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/vulkansdk.tar.xz -C /usr/local/bin --strip-components=3 "${VULKAN_SDK_VERSION}/x86_64/bin/glslc" \
    && rm /tmp/vulkansdk.tar.xz

# CMake >= 3.24 (22.04 ships 3.22), pinned in requirements.txt.
COPY requirements.txt /tmp/kggml-linux-baseline-requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/kggml-linux-baseline-requirements.txt

ENV CC=gcc CXX=g++ JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
