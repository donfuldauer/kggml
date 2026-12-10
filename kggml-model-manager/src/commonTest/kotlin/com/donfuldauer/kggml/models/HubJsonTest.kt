package com.donfuldauer.kggml.models

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.fail

class HubJsonTest {
    @Test
    fun parsesValidDocuments() {
        assertEquals(
            mapOf(
                "a" to listOf(1L, -2L, 1.5, -0.25e2, true, false, null),
                "b" to mapOf("c" to "d"),
                "e" to emptyList<Any?>(),
                "f" to emptyMap<String, Any?>(),
            ),
            HubJson.parse(""" { "a" : [1, -2, 1.5, -0.25e2, true, false, null], "b": {"c":"d"}, "e": [], "f": {} } """),
        )
        assertEquals(Long.MAX_VALUE, HubJson.parse("9223372036854775807"))
        assertEquals(Long.MIN_VALUE, HubJson.parse("-9223372036854775808"))
        assertEquals(9.223372036854775808E18, HubJson.parse("9223372036854775808"))
        assertEquals(0L, HubJson.parse("0"))
        assertEquals(1e3, HubJson.parse("1E+3"))
        assertEquals(mapOf("k" to 2L), HubJson.parse("""{"k":1,"k":2}"""), "duplicate keys: the last wins")
        assertEquals("\"\\/\b\u000c\n\r\tA\u00fc\uD83D\uDE00", HubJson.parse(""""\"\\\/\b\f\n\r\t\u0041\u00FC\uD83D\uDE00""""))
        assertEquals("ü😀", HubJson.parse("\"ü😀\"".encodeToByteArray()))
        val deep = "[".repeat(HubJson.MAX_DEPTH) + "]".repeat(HubJson.MAX_DEPTH)
        assertIs<List<*>>(HubJson.parse(deep))
    }

    @Test
    fun rejectsInvalidDocuments() {
        listOf(
            "", " ", "{", "}", "[1,]", "[1 2]", "{\"a\"}", "{\"a\":}", "{a:1}", "{\"a\":1,}", "01", "-", "1.", ".5", "1e",
            "+1", "NaN", "tru", "nul", "\"abc", "\"\\x\"", "\"\\u12\"", "\"\\uZZZZ\"", "\"\\uD83D\"", "\"\\uDE00\"",
            "\"\\uD83D\\u0041\"", "\"a\u0001\"", "[1] x", "{} {}", "1e400",
            "[".repeat(HubJson.MAX_DEPTH + 1) + "]".repeat(HubJson.MAX_DEPTH + 1),
        ).forEach { assertFailsWith<HuggingFaceResponseException>(it) { HubJson.parse(it) } }
        assertFailsWith<HuggingFaceResponseException> { HubJson.parse(byteArrayOf(0x22, 0xC3.toByte(), 0x22)) }
        assertFailsWith<HuggingFaceResponseException> { HubJson.parse("[".repeat(10_000)) }
    }

    @Test
    fun writesFlatObjectsThatParseBack() {
        val fields = listOf("s" to "a\"b\\c\n\r\t\u0001\u007fü", "l" to 5_000_000_000L, "i" to 3, "b" to true, "n" to null)
        val json = HubJson.writeObject(fields)
        assertEquals("""{"s":"a\"b\\c\n\r\t\u0001\u007fü","l":5000000000,"i":3,"b":true,"n":null}""", json)
        assertEquals(
            mapOf("s" to "a\"b\\c\n\r\t\u0001\u007fü", "l" to 5_000_000_000L, "i" to 3L, "b" to true, "n" to null),
            HubJson.parse(json),
        )
        assertFailsWith<IllegalArgumentException> { HubJson.writeObject(listOf("d" to 1.5)) }
    }

    /** Seeded mutations of the Hub fixtures: the parser returns a value or throws [HuggingFaceResponseException], only. */
    @Test
    fun mutatedFixturesFailOnlyWithResponseExceptions() {
        val random = Random(294)
        val seeds = listOf(HubFixtures.revision(), HubFixtures.rootTree, HubFixtures.revision(gated = "\"manual\""))
            .map { it.encodeToByteArray() }
        val specials = "{}[]\",:\\-0123456789eE.tfn \u0000".encodeToByteArray()
        var parsed = 0
        for (seed in seeds) {
            for (cut in 0..seed.size) check(seed.copyOf(cut)).also { if (it) parsed++ }
            repeat(MUTANTS) {
                val bytes = seed.copyOf()
                repeat(1 + random.nextInt(4)) {
                    val at = random.nextInt(bytes.size)
                    bytes[at] = when (random.nextInt(3)) {
                        0 -> (bytes[at].toInt() xor (1 shl random.nextInt(8))).toByte()
                        1 -> specials[random.nextInt(specials.size)]
                        else -> random.nextInt(256).toByte()
                    }
                }
                val insertAt = random.nextInt(bytes.size + 1)
                val insert = ByteArray(random.nextInt(3)) { specials[random.nextInt(specials.size)] }
                if (check(bytes.copyOfRange(0, insertAt) + insert + bytes.copyOfRange(insertAt, bytes.size))) parsed++
            }
        }
        check(("[".repeat(10_000) + "]".repeat(10_000)).encodeToByteArray())
        check(("{\"a\":".repeat(10_000)).encodeToByteArray())
        assertEquals(true, parsed > 0, "some mutants still parse")
    }

    private fun check(bytes: ByteArray): Boolean = try {
        val _ = HubJson.parse(bytes)
        true
    } catch (_: HuggingFaceResponseException) {
        false
    } catch (e: Throwable) {
        fail("unexpected ${e::class.simpleName} for ${bytes.decodeToString()}: ${e.message}")
    }

    private companion object {
        const val MUTANTS = 2_000
    }
}
