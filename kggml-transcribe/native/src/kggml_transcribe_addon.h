/*
 * kggml_transcribe_addon.h - INTERNAL add-on interface of libkggml_transcribe (#403): how a model-family add-on module
 * (libkggml_transcribe_fastconformer, :kggml-transcribe-fastconformer) adds its transcribe.cpp family to the engine.
 * Exported (an add-on is a separate shared library or prelinked archive), but not public API: apps never call these,
 * and they may change in any release together with the add-ons, which are always built from the same Kggml version
 * and transcribe.cpp pin (kggml_transcribe_addon_register_family() checks the version).
 *
 * An add-on compiles transcribe.cpp's src/arch/<family>/ sources only. Their references to transcribe.cpp's shared
 * scaffolding (loader, front ends, tokenizer, conformer blocks, the transcribe_model / transcribe_session bases)
 * resolve against libkggml_transcribe, which exports that scaffolding for this purpose (src/kggml_transcribe.map), so
 * the process holds one copy of it. The family's architecture table (transcribe::Arch) is registered here and
 * transcribe.cpp's architecture registry finds it by its GGUF general.architecture name.
 */
#ifndef KGGML_TRANSCRIBE_ADDON_H
#define KGGML_TRANSCRIBE_ADDON_H

#include "kggml_transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Version of this interface; an add-on built against another one refuses to install. Bump on every change. */
#define KGGML_TRANSCRIBE_ADDON_INTERFACE 1

/** Most families add-ons may register in one process. */
#define KGGML_TRANSCRIBE_ADDON_MAX_FAMILIES 8

/** KGGML_TRANSCRIBE_ADDON_INTERFACE of the loaded libkggml_transcribe. */
KGGML_TRANSCRIBE_API int32_t kggml_transcribe_addon_interface(void);

/**
 * Registers the transcribe.cpp model family `family` (its GGUF general.architecture, e.g. "parakeet") whose
 * architecture table is `arch` (a `const transcribe::Arch *` with static storage duration, built from the same
 * transcribe.cpp pin). `interface_version` must be KGGML_TRANSCRIBE_ADDON_INTERFACE and `kggml_version` equal
 * kggml_transcribe_version(), otherwise KGGML_STATUS_INVALID_ARGUMENT (an add-on of another Kggml version). Registering
 * the same table again is a no-op (OK); another table under a name already compiled into the engine or registered is
 * KGGML_STATUS_INVALID_ARGUMENT. Thread-safe; a registered family is never removed. Models loaded afterwards may be
 * of the family, and kggml_transcribe_families() lists it.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_addon_register_family(int32_t interface_version,
                                                                         const char * kggml_version,
                                                                         const char * family, const void * arch);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_TRANSCRIBE_ADDON_H */
