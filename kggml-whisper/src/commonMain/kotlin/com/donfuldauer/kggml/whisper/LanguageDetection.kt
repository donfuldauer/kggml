package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Result of [WhisperEngine.detectLanguage].
 *
 * Experimental (#301): the shape of language results may still change with word-level results (#303).
 *
 * @property language code of the most likely language (whisper's codes, mostly ISO 639-1: `"en"`, `"de"`, `"haw"`,
 *   `"yue"`); equal to `probabilities.first().language`.
 * @property probability probability of [language], in `[0, 1]`.
 * @property probabilities every language the model supports, by descending probability (ties by whisper's language
 *   order); the probabilities sum to 1.
 */
@ExperimentalKggmlApi
public data class LanguageDetection(
    val language: String,
    val probability: Float,
    val probabilities: List<LanguageProbability>,
)

/**
 * The probability of one language in a [LanguageDetection].
 *
 * Experimental (#301): see [LanguageDetection].
 *
 * @property language code of the language (whisper's codes, e.g. `"en"`, `"zh"`, `"haw"`, `"yue"`).
 * @property name whisper's lower-case English name of the language, e.g. `"german"`.
 * @property probability in `[0, 1]`.
 */
@ExperimentalKggmlApi
public data class LanguageProbability(val language: String, val name: String, val probability: Float)
