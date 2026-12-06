// A stand-in for a second, unrelated copy of ggml loaded into the process (issue #285): it exports two of the symbols
// the duplicate-ggml scan compares (src/duplicate_ggml.cpp), defined here instead of in Kggml's ggml. Never called.

#if defined(_WIN32)
#    define KGGML_FAKE_EXPORT extern "C" __declspec(dllexport)
#else
#    define KGGML_FAKE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

KGGML_FAKE_EXPORT void * ggml_init(void * params);
KGGML_FAKE_EXPORT unsigned long ggml_backend_reg_count(void);

void * ggml_init(void * params) {
    return params;
}

unsigned long ggml_backend_reg_count(void) {
    return 0;
}
