package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.InvalidInputException

/**
 * whisper.cpp's language table (`g_lang` in `src/whisper.cpp`), by language id: codes and lower-case English names.
 * Mirrored here so that a language can be validated before any native call; `NativeWhisperEngineContract` compares it
 * entry by entry with `kggml_whisper_lang_code` / `kggml_whisper_lang_name`, so a whisper.cpp bump that changes the
 * list fails the tests.
 */
internal object WhisperLanguages {
    /** The `language` value that asks for detection. */
    const val AUTO: String = "auto"

    private val TABLE: List<Pair<String, String>> = listOf(
        "en" to "english", "zh" to "chinese", "de" to "german", "es" to "spanish",
        "ru" to "russian", "ko" to "korean", "fr" to "french", "ja" to "japanese",
        "pt" to "portuguese", "tr" to "turkish", "pl" to "polish", "ca" to "catalan",
        "nl" to "dutch", "ar" to "arabic", "sv" to "swedish", "it" to "italian",
        "id" to "indonesian", "hi" to "hindi", "fi" to "finnish", "vi" to "vietnamese",
        "he" to "hebrew", "uk" to "ukrainian", "el" to "greek", "ms" to "malay",
        "cs" to "czech", "ro" to "romanian", "da" to "danish", "hu" to "hungarian",
        "ta" to "tamil", "no" to "norwegian", "th" to "thai", "ur" to "urdu",
        "hr" to "croatian", "bg" to "bulgarian", "lt" to "lithuanian", "la" to "latin",
        "mi" to "maori", "ml" to "malayalam", "cy" to "welsh", "sk" to "slovak",
        "te" to "telugu", "fa" to "persian", "lv" to "latvian", "bn" to "bengali",
        "sr" to "serbian", "az" to "azerbaijani", "sl" to "slovenian", "kn" to "kannada",
        "et" to "estonian", "mk" to "macedonian", "br" to "breton", "eu" to "basque",
        "is" to "icelandic", "hy" to "armenian", "ne" to "nepali", "mn" to "mongolian",
        "bs" to "bosnian", "kk" to "kazakh", "sq" to "albanian", "sw" to "swahili",
        "gl" to "galician", "mr" to "marathi", "pa" to "punjabi", "si" to "sinhala",
        "km" to "khmer", "sn" to "shona", "yo" to "yoruba", "so" to "somali",
        "af" to "afrikaans", "oc" to "occitan", "ka" to "georgian", "be" to "belarusian",
        "tg" to "tajik", "sd" to "sindhi", "gu" to "gujarati", "am" to "amharic",
        "yi" to "yiddish", "lo" to "lao", "uz" to "uzbek", "fo" to "faroese",
        "ht" to "haitian creole", "ps" to "pashto", "tk" to "turkmen", "nn" to "nynorsk",
        "mt" to "maltese", "sa" to "sanskrit", "lb" to "luxembourgish", "my" to "myanmar",
        "bo" to "tibetan", "tl" to "tagalog", "mg" to "malagasy", "as" to "assamese",
        "tt" to "tatar", "haw" to "hawaiian", "ln" to "lingala", "ha" to "hausa",
        "ba" to "bashkir", "jw" to "javanese", "su" to "sundanese", "yue" to "cantonese",
    )

    /** Codes by id (`"en"` = 0 … `"yue"` = 99). */
    val CODES: List<String> = TABLE.map { it.first }

    /** whisper's lower-case English names by id (`"english"`, `"german"`, …). */
    val NAMES: List<String> = TABLE.map { it.second }

    private val IDS: Map<String, Int> = buildMap {
        TABLE.forEachIndexed { id, (code, name) ->
            put(code, id)
            put(name, id)
        }
    }

    /** Id of a code or whisper name, case-insensitively (`"de"`, `"DE"`, `"German"`), or `-1` if unknown. */
    fun idOf(language: String): Int = IDS[language.lowercase()] ?: -1

    /**
     * Normalizes [language] for a model with [count] languages (1 = English-only): `null` stays `null` (the model
     * default), any spelling of `"auto"` becomes [AUTO], and a code or name becomes its code.
     *
     * @throws InvalidInputException for an unknown language, one beyond the model's languages (`"yue"` on a 99-language
     *   model), or any language other than English on an English-only model.
     */
    fun normalize(language: String?, count: Int): String? = when {
        language == null -> null
        language.equals(AUTO, ignoreCase = true) -> AUTO
        else -> CODES[supportedId(language, count)]
    }

    /** Id of [language] if a model with [count] languages supports it; otherwise throws as described in [normalize]. */
    private fun supportedId(language: String, count: Int): Int {
        val id = idOf(language)
        val problem = when {
            id < 0 -> "unknown language '$language'"
            count <= 1 && id != 0 -> "language '$language' is not supported: the model is English-only"
            id >= count -> "language '$language' is not supported by this model ($count languages)"
            else -> null
        }
        if (problem != null) throw InvalidInputException(problem)
        return id
    }
}
