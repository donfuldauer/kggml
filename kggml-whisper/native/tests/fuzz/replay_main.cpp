// replay_main.cpp - runs a fuzz target over files and directories without libFuzzer (issue #151).
//
// Linked into the *_replay executables: the regular CTest suite replays the seed corpus and every saved regression
// input through each target on every PR, with any compiler (GCC, MSVC) and without fuzzing instrumentation. With
// libFuzzer builds (KGGML_FUZZ=ON) the fuzzer's own main() is used instead.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size);

namespace {

int replay(const std::filesystem::path & file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", file.string().c_str());
        return 1;
    }
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::printf("replay %s (%zu bytes)\n", file.filename().string().c_str(), bytes.size());
    LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    int replayed = 0;
    for (int i = 1; i < argc; ++i) {
        const std::filesystem::path arg(argv[i]);
        if (std::filesystem::is_directory(arg)) {
            for (const auto & entry : std::filesystem::directory_iterator(arg)) {
                if (entry.is_regular_file()) {
                    if (replay(entry.path()) != 0) {
                        return 1;
                    }
                    ++replayed;
                }
            }
        } else {
            if (replay(arg) != 0) {
                return 1;
            }
            ++replayed;
        }
    }
    // The empty input is always a case.
    LLVMFuzzerTestOneInput(nullptr, 0);
    std::printf("replayed %d input(s)\n", replayed);
    return replayed > 0 ? 0 : 1;
}
