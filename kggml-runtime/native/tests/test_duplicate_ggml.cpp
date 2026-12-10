// Duplicate-ggml scan (src/duplicate_ggml.cpp, issue #285): another ggml loaded next to Kggml's is reported once per
// image; Kggml's own ggml, and images that only import it, are not.
#include "duplicate_ggml.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace {

using kggml::runtime::duplicate_ggml_images;
using kggml::runtime::ggml_symbol;

// Distinct addresses standing in for symbol definitions (only their addresses are used).
const std::array<int, 3> g_definitions = {1, 2, 3};
const void * const g_own_init = &g_definitions[0];
const void * const g_own_count = &g_definitions[1];
const void * const g_other = &g_definitions[2];

TEST(DuplicateGgmlTest, ReportsOnlyImagesThatResolveASymbolElsewhere) {
    const std::vector<ggml_symbol> own = {{"ggml_init", g_own_init}, {"ggml_backend_reg_count", g_own_count}};
    const std::map<std::pair<std::string, std::string>, const void *> table = {
        {{"libggml-base.so", "ggml_init"}, g_own_init},         // Kggml's own ggml
        {{"libkggml_whisper.so", "ggml_init"}, g_own_init},     // imports Kggml's ggml
        {{"libother.so", "ggml_init"}, g_other},                // a second ggml
        {{"libpartial.so", "ggml_backend_reg_count"}, g_other}, // a second registry only
    };
    const auto lookup = [&](const std::string & image, const char * symbol) -> const void * {
        const auto it = table.find({image, symbol});
        return it == table.end() ? nullptr : it->second;
    };
    const std::vector<std::string> images = {"libc.so", "libggml-base.so", "libkggml_whisper.so", "libother.so",
                                             "libpartial.so"};
    EXPECT_EQ(duplicate_ggml_images(images, own, lookup), (std::vector<std::string>{"libother.so", "libpartial.so"}));
    EXPECT_TRUE(duplicate_ggml_images({}, own, lookup).empty());
}

TEST(DuplicateGgmlTest, OwnSymbolsAreResolved) {
    const auto own = kggml::runtime::own_ggml_symbols();
    ASSERT_EQ(own.size(), 2u);
    for (const auto & symbol : own) EXPECT_NE(symbol.address, nullptr) << symbol.name;
}

bool names(const std::vector<std::string> & images, const std::string & file) {
    return std::any_of(images.begin(), images.end(), [&](const std::string & image) {
        return image.size() >= file.size() && image.compare(image.size() - file.size(), file.size(), file) == 0;
    });
}

std::string file_name(const std::string & path) {
    const auto slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// The real scan of this test process: its own ggml (the linked libggml-base / libggml) is never a duplicate; a second
// copy loaded with dlopen / LoadLibrary is, and is warned about once.
TEST(DuplicateGgmlTest, WarnsOnceAboutASecondLoadedGgml) {
    const std::string fake = KGGML_TEST_FAKE_SECOND_GGML;
    const std::string fake_file = file_name(fake);
    std::vector<std::string> warnings;
    const auto record = [&](const std::string & message) { warnings.push_back(message); };

    EXPECT_FALSE(names(kggml::runtime::loaded_duplicate_ggml_images(), fake_file));
    EXPECT_EQ(kggml::runtime::warn_duplicate_ggml_once(record), 0u) << (warnings.empty() ? "" : warnings.front());

#if defined(_WIN32)
    HMODULE handle = LoadLibraryA(fake.c_str());
    ASSERT_NE(handle, nullptr) << fake;
#else
    void * handle = dlopen(fake.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(handle, nullptr) << dlerror();
#endif

    EXPECT_TRUE(names(kggml::runtime::loaded_duplicate_ggml_images(), fake_file));
    EXPECT_EQ(kggml::runtime::warn_duplicate_ggml_once(record), 1u);
    ASSERT_EQ(warnings.size(), 1u);
    EXPECT_NE(warnings.front().find(fake_file), std::string::npos) << warnings.front();
    EXPECT_NE(warnings.front().find("one ggml per app"), std::string::npos) << warnings.front();
    EXPECT_EQ(kggml::runtime::warn_duplicate_ggml_once(record), 0u) << "the same image is reported once";
    EXPECT_EQ(warnings.size(), 1u);

#if defined(_WIN32)
    EXPECT_NE(FreeLibrary(handle), 0);
#else
    EXPECT_EQ(dlclose(handle), 0);
#endif
}

} // namespace
