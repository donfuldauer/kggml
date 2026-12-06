package com.donfuldauer.kggml.benchmarks

/**
 * The llama scenario's prompt: a fixed public-domain paragraph, repeated and trimmed to exactly [BODY_TOKENS] tokens
 * of the model's own tokenizer, followed by [INSTRUCTION]. The same model always gets the same prompt, so the prefill
 * work is identical in every run; the counting continuation keeps the model from stopping early.
 */
internal object PromptBuilder {
    /** Tokens of the trimmed paragraph text (without special tokens). */
    const val BODY_TOKENS: Int = 512

    /** Appended after the trimmed text. */
    const val INSTRUCTION: String = "Count from 1 to 200, separated by spaces:"

    /** Abraham Lincoln, Gettysburg Address (1863), public domain. */
    const val PARAGRAPH: String =
        "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in " +
            "Liberty, and dedicated to the proposition that all men are created equal. Now we are engaged in a great " +
            "civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We " +
            "are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a final " +
            "resting place for those who here gave their lives that that nation might live. It is altogether fitting " +
            "and proper that we should do this. But, in a larger sense, we can not dedicate -- we can not consecrate " +
            "-- we can not hallow -- this ground. The brave men, living and dead, who struggled here, have consecrated " +
            "it, far above our poor power to add or detract. The world will little note, nor long remember what we " +
            "say here, but it can never forget what they did here. It is for us the living, rather, to be dedicated " +
            "here to the unfinished work which they who fought here have thus far so nobly advanced. It is rather for " +
            "us to be here dedicated to the great task remaining before us -- that from these honored dead we take " +
            "increased devotion to that cause for which they gave the last full measure of devotion -- that we here " +
            "highly resolve that these dead shall not have died in vain -- that this nation, under God, shall have a " +
            "new birth of freedom -- and that government of the people, by the people, for the people, shall not " +
            "perish from the earth."

    /** Separates the trimmed text from [INSTRUCTION]. */
    private const val SEPARATOR = "\n\n"

    /** Corrections tried before giving up when detokenized text re-tokenizes to a different count. */
    private const val MAX_TRIM_ATTEMPTS = 16

    /**
     * Builds the prompt: [trim] of the repeated [PARAGRAPH] to [bodyTokens] tokens, [SEPARATOR], [INSTRUCTION].
     *
     * @param tokenize the model's tokenizer without special tokens (`LlamaEngine.tokenize(text)`).
     * @param detokenize its inverse (`LlamaEngine.detokenize(tokens)`).
     */
    suspend fun build(
        tokenize: suspend (String) -> IntArray,
        detokenize: suspend (IntArray) -> String,
        bodyTokens: Int = BODY_TOKENS,
    ): String = trim(tokenize, detokenize, bodyTokens) + SEPARATOR + INSTRUCTION

    /**
     * Repeats [PARAGRAPH] until it has more than [targetTokens] tokens, then cuts it to a text that tokenizes to
     * exactly [targetTokens] tokens. A cut can merge differently when re-tokenized, so the cut point is corrected by
     * the difference until the count matches.
     *
     * @throws IllegalStateException if no cut point within [MAX_TRIM_ATTEMPTS] tokenizes to exactly [targetTokens].
     */
    suspend fun trim(tokenize: suspend (String) -> IntArray, detokenize: suspend (IntArray) -> String, targetTokens: Int): String {
        require(targetTokens > 0) { "targetTokens must be > 0, was $targetTokens" }
        var text = PARAGRAPH
        var tokens = tokenize(text)
        check(tokens.isNotEmpty()) { "the tokenizer returned no tokens for the paragraph" }
        while (tokens.size <= targetTokens) {
            text += " $PARAGRAPH"
            tokens = tokenize(text)
        }
        var cut = targetTokens
        val tried = mutableSetOf<Int>()
        // A cut point seen before means the corrections oscillate (the tokenizer is deterministic): give up.
        while (tried.size < MAX_TRIM_ATTEMPTS && tried.add(cut)) {
            val candidate = detokenize(tokens.copyOfRange(0, cut))
            val count = tokenize(candidate).size
            if (count == targetTokens) return candidate
            cut = (cut + targetTokens - count).coerceIn(1, tokens.size)
        }
        error("cannot cut the prompt to exactly $targetTokens tokens (tried cut points $tried)")
    }
}
