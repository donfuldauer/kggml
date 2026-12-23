package com.donfuldauer.kggml.llama.grammar

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue

/** Keyword combinations, `$ref` pointers, bounds and every rejection path of [JsonSchemaToGbnf]. */
class JsonSchemaToGbnfEdgeCaseTest {
    private val d = '$'

    private fun rules(schema: String): Map<String, String> =
        JsonSchemaToGbnf.convert(schema).lines().filter { it.isNotBlank() }.associate {
            val (name, body) = it.split(" ::= ", limit = 2)
            name to body
        }

    /** The schema is rejected with an [InvalidInputException] whose message ends with [reason]. */
    private fun assertRejected(schema: String, reason: String) {
        val e = assertFailsWith<InvalidInputException>(schema) { JsonSchemaToGbnf.convert(schema) }
        assertEquals("Unsupported JSON schema: $reason", e.message, schema)
    }

    @Test
    fun invalidJsonIsWrappedWithTheParserDiagnosticAndCause() {
        val e = assertFailsWith<InvalidInputException> { JsonSchemaToGbnf.convert("""{"type":}""") }
        assertEquals("JSON schema is not valid JSON: unexpected character '}' at offset 8", e.message)
        assertIs<JsonException>(e.cause)
    }

    @Test
    fun everyUnsupportedKeywordIsRejectedNeverIgnored() {
        for (keyword in listOf("pattern", "patternProperties", "not", "if", "then", "else", "dependentSchemas")) {
            assertRejected("""{"type":"string","$keyword":{}}""", "keyword '$keyword' is not supported")
        }
    }

    /** Documented in [LlamaGrammar.jsonSchema]: `multipleOf`, like the numeric bounds and `format`, is not enforced. */
    @Test
    fun numericRestrictionsConvertLikeThePlainNumber() {
        for (type in listOf("integer", "number")) {
            val plain = rules("""{"type":"$type"}""")
            assertEquals(plain, rules("""{"type":"$type","multipleOf":5}"""))
            assertEquals(plain, rules("""{"type":"$type","minimum":1,"exclusiveMaximum":9}"""))
        }
    }

    @Test
    fun dynamicAndRecursiveReferencesAreRejected() {
        val anchor = """{"${d}dynamicAnchor":"n","type":"integer"}"""
        assertRejected("""{"${d}defs":{"n":$anchor},"${d}dynamicRef":"#n"}""", "keyword '${d}dynamicRef' is not supported")
        assertRejected(
            """{"type":"object","properties":{"c":{"${d}recursiveRef":"#"}}}""",
            "keyword '${d}recursiveRef' is not supported",
        )
    }

    @Test
    fun schemaShapesAreValidated() {
        assertRejected("""{"type":5}""", "'type' must be a string or an array of strings")
        assertRejected("""{"type":[1]}""", "'type' must be a string or an array of strings")
        assertRejected("""{"type":[]}""", "'type' must not be empty")
        assertRejected("""{"properties":{"a":false}}""", "'false' schema accepts nothing")
        assertRejected("""{"properties":{"a":1}}""", "a schema must be an object or a boolean")
        assertRejected("""{"properties":[1]}""", "'properties' must be an object")
        assertRejected("""{"properties":{"a":{}},"required":"a"}""", "'required' must be an array")
        assertRejected("""{"properties":{"a":{}},"required":[1]}""", "'required' must contain strings")
        assertRejected("""{"enum":"a"}""", "'enum' must be an array")
        assertRejected("""{"enum":[]}""", "'enum' must not be empty")
        assertRejected("""{"anyOf":{}}""", "'anyOf' / 'oneOf' must be an array")
        assertRejected("""{"oneOf":[]}""", "'anyOf' / 'oneOf' must not be empty")
    }

    @Test
    fun integerKeywordsMustBeIntegralAndWithinTheRepetitionLimit() {
        assertRejected("""{"type":"array","minItems":"2"}""", "'minItems' must be an integer")
        assertRejected("""{"type":"array","minItems":2.5}""", "'minItems' must be an integer")
        assertRejected("""{"type":"array","minItems":-1}""", "'minItems' must be in 0..2000, was -1")
        assertRejected("""{"type":"string","maxLength":2001}""", "'maxLength' must be in 0..2000, was 2001")
        assertRejected("""{"type":"string","minLength":2,"maxLength":1}""", "maxLength (1) < minLength (2)")
        assertEquals(""""\"" char{0,2000} "\"" space""", rules("""{"type":"string","maxLength":2000}""")["root-1"])
        // An integral number written with a fraction or exponent is accepted.
        assertEquals(
            """"[" space integer ( "," space integer )+ "]" space""",
            rules("""{"type":"array","items":{"type":"integer"},"minItems":2.0}""")["root-1"],
        )
        assertEquals(""""\"" char{10,} "\"" space""", rules("""{"type":"string","minLength":1e1}""")["root-1"])
    }

    @Test
    fun boundsStayWithinWhatLlamaCppCanRepeat() {
        assertRejected("""{"type":"string","minLength":2001}""", "'minLength' must be in 0..2000, was 2001")
        assertEquals(""""\"" char{2000,} "\"" space""", rules("""{"type":"string","minLength":2000}""")["root-1"])
        // The optional group around a possibly empty array counts as one more repetition.
        assertRejected("""{"type":"array","maxItems":2000}""", "'maxItems' must be in 0..1999 unless 'minItems' is at least 1, was 2000")
        assertEquals(
            """"[" space ( value ( "," space value ){0,1998} )? "]" space""",
            rules("""{"type":"array","maxItems":1999}""")["root-1"],
        )
        assertEquals(
            """"[" space value ( "," space value ){0,1999} "]" space""",
            rules("""{"type":"array","minItems":1,"maxItems":2000}""")["root-1"],
        )
    }

    @Test
    fun restrictingSiblingsOfRefAndAlternativesAreRejected() {
        val ab = """"properties":{"a":{"type":"string"},"b":{"type":"string"}}"""
        assertRejected(
            """{"type":"object",$ab,"anyOf":[{"required":["a"]},{"required":["b"]}]}""",
            "keyword 'properties' is not supported next to 'anyOf'",
        )
        assertRejected("""{"oneOf":[{$ab}],"required":["a"]}""", "keyword 'required' is not supported next to 'oneOf'")
        assertRejected("""{"anyOf":[{"required":["a"]}]}""", "required properties without a schema: a")
        assertRejected("""{"anyOf":[{}],"oneOf":[{}]}""", "keyword 'oneOf' is not supported next to 'anyOf'")
        assertRejected("""{"enum":[1],"anyOf":[{}]}""", "keyword 'anyOf' is not supported next to 'enum'")
        val ref = """"${d}defs":{"x":{$ab},"any":{}},"${d}ref":"#/${d}defs"""
        assertRejected("""{$ref/x","properties":{"q":{}}}""", "keyword 'properties' is not supported next to '${d}ref'")
        assertRejected("""{$ref/x","required":["a"]}""", "keyword 'required' is not supported next to '${d}ref'")
        assertRejected("""{$ref/x","enum":[{}]}""", "keyword 'enum' is not supported next to '${d}ref'")
        for ((target, type) in listOf("x" to "string", "any" to "object")) {
            assertRejected(
                """{$ref/$target","type":"$type"}""",
                "keyword 'type' is not supported next to '${d}ref' unless the referenced schema accepts only that type",
            )
        }
    }

    @Test
    fun annotationsAndRedundantSiblingsAreAllowed() {
        val x = """"${d}defs":{"x":{"properties":{"a":{"type":"string"}}}}"""
        val plain = rules("""{$x,"${d}ref":"#/${d}defs/x"}""")
        val siblings = """"title":"T","description":"D","default":null,"type":"object","required":[],"properties":{},"maxLength":3"""
        assertEquals(plain, rules("""{$x,"${d}ref":"#/${d}defs/x",$siblings}"""))
        assertEquals(
            rules("""{$x,"anyOf":[{"${d}ref":"#/${d}defs/x"},{"type":"object"}]}"""),
            rules("""{$x,"anyOf":[{"${d}ref":"#/${d}defs/x"},{"type":"object"}],$siblings}"""),
        )
        // Recursion ends, and every alternative and literal behind the reference counts.
        val node = """{"anyOf":[{"type":"object","properties":{"n":{"${d}ref":"#/${d}defs/n","type":["object","null"]}}},{"const":null}]}"""
        assertEquals("ref-n", rules("""{"${d}defs":{"n":$node},"${d}ref":"#/${d}defs/n","type":["null","object"]}""")["root"])
    }

    @Test
    fun typeNarrowsLiteralsAndAlternatives() {
        assertEquals(""""\"a\"" space""", rules("""{"type":"string","enum":["a",1,null]}""")["root-1"])
        assertEquals(""""1" space | "null" space""", rules("""{"type":["integer","null"],"enum":["a",1,1.5,null]}""")["root-1"])
        assertEquals(""""\"ab\"" space""", rules("""{"enum":["a","ab","abc"],"minLength":2,"maxLength":2}""")["root-1"])
        assertEquals(""""\"a\"" space""", rules("""{"type":"string","const":"a","enum":["a","b"]}""")["root"])
        val none = "value is accepted by the 'type', 'minLength' and 'maxLength' next to it"
        assertRejected("""{"type":"string","enum":[1]}""", "no 'enum' $none")
        assertRejected("""{"type":"string","const":1}""", "no 'const' $none")
        assertRejected("""{"const":3,"enum":[1,2]}""", "the 'const' value is not one of the 'enum' values")
        assertRejected("""{"enum":[[1]],"maxItems":0}""", "keyword 'maxItems' is not supported next to 'enum'")
        assertRejected("""{"type":"wat","enum":["a"]}""", "unknown type 'wat'")

        val g = rules("""{"type":"string","anyOf":[{"maxLength":3},{"enum":["long",5]},{"type":["string","null"]}]}""")
        assertEquals(""""\"long\"" space""", g["root-1"])
        assertTrue("root-0 | root-1 | string" in g.values, "$g")
        assertEquals("integer | integer", rules("""{"type":"integer","anyOf":[{"type":"number"},true]}""")["root-1"])
        assertRejected(
            """{"type":"string","anyOf":[{"type":"string"},{"type":"null"}]}""",
            "the 'type' next to 'anyOf' excludes an alternative of type null",
        )
    }

    @Test
    fun typeSpecificKeywordsImplyTheirType() {
        assertRejected("""{"required":["a"]}""", "required properties without a schema: a")
        assertEquals(""""\"" char{0,3} "\"" space""", rules("""{"maxLength":3}""")["root-1"])
        assertEquals(""""[" space value ( "," space value )* "]" space""", rules("""{"minItems":1}""")["root-1"])
        assertEquals("value", rules("""{"minLength":0,"required":[]}""")["root"])
    }

    @Test
    fun tuplesHonourItemsAndLengthBounds() {
        val tuple = """"type":"array","prefixItems":[{"type":"integer"},{"type":"boolean"}]"""
        fun body(more: String) = rules("{$tuple,$more}")["root-1"]
        val exact = """"[" space integer "," space boolean "]" space"""
        assertEquals(exact, body(""""minItems":1"""))
        assertEquals(exact, body(""""items":false,"maxItems":5"""))
        assertEquals(exact, body(""""items":{"type":"string"},"maxItems":2"""))
        assertEquals(""""[" space integer "]" space""", body(""""maxItems":1"""))
        assertEquals(""""[" space "]" space""", body(""""maxItems":0"""))
        assertEquals(""""[" space integer "," space boolean ( "," space string )* "]" space""", body(""""items":{"type":"string"}"""))
        assertEquals(
            """"[" space integer "," space boolean ( "," space string ){1,3} "]" space""",
            body(""""items":{"type":"string"},"minItems":3,"maxItems":5"""),
        )
        assertEquals(""""[" space integer "," space boolean ( "," space value )+ "]" space""", body(""""minItems":3"""))
        assertEquals(
            """"[" space ( null ( "," space null )* )? "]" space""",
            rules("""{"prefixItems":[],"items":{"type":"null"}}""")["root-1"],
        )
        assertRejected(
            """{$tuple,"items":false,"minItems":3}""",
            "minItems (3) is more than the 2 'prefixItems' that 'items: false' allows",
        )
        assertRejected("""{$tuple,"minItems":2,"maxItems":1}""", "maxItems (1) < minItems (2)")
        assertRejected("""{"type":"array","prefixItems":{}}""", "'prefixItems' must be an array")
    }

    @Test
    fun allOfRejectsMalformedAndNonObjectKeywords() {
        assertRejected("""{"allOf":{"type":"string"}}""", "'allOf' must be an array")
        assertRejected("""{"allOf":[]}""", "'allOf' must not be empty")
        assertRejected("""{"allOf":[{"properties":[]}]}""", "'properties' must be an object")
        assertRejected("""{"allOf":[{"properties":{"a":{}},"required":"a"}]}""", "'required' must be an array")
        for (k in listOf("items", "prefixItems", "minItems", "maxLength")) {
            assertRejected("""{"allOf":[{"$k":1}]}""", "keyword '$k' is not supported inside 'allOf': only object schemas are")
        }
        // They restrict no object, so they are irrelevant once a component describes one.
        assertEquals(""""{" space ( root-a-kv )? "}" space""", rules("""{"allOf":[{"maxItems":2},{"properties":{"a":{}}}]}""")["root-1"])
    }

    @Test
    fun stringLengthBounds() {
        assertEquals(""""\"" char{3,} "\"" space""", rules("""{"type":"string","minLength":3}""")["root-1"])
        assertEquals(""""\"" char{0,4} "\"" space""", rules("""{"type":"string","maxLength":4}""")["root-1"])
        assertEquals(""""\"" char{2} "\"" space""", rules("""{"type":"string","minLength":2,"maxLength":2}""")["root-1"])
        // minLength 0 without maxLength is the unconstrained primitive.
        assertEquals("string", rules("""{"type":"string","minLength":0}""")["root"])
    }

    @Test
    fun arrayShapesWithoutExplicitType() {
        assertEquals(
            """"[" space ( boolean ( "," space boolean )* )? "]" space""",
            rules("""{"items":{"type":"boolean"}}""")["root-1"],
        )
        assertEquals(""""[" space "]" space""", rules("""{"prefixItems":[]}""")["root-1"])
        assertEquals(
            """"[" space value ( "," space value )* "]" space""",
            rules("""{"type":"array","minItems":1}""")["root-1"],
        )
    }

    @Test
    fun arraysThatAdmitNoItemAreTheEmptyArray() {
        val empty = """"[" space "]" space"""
        assertEquals(empty, rules("""{"type":"array","items":false}""")["root-1"])
        assertEquals(empty, rules("""{"items":false}""")["root-1"])
        assertEquals(empty, rules("""{"type":"array","items":false,"maxItems":3}""")["root-1"])
        assertEquals(empty, rules("""{"type":"array","items":false,"maxItems":0}""")["root-1"])
        // Without room for an item, what `items` says does not matter.
        assertEquals(empty, rules("""{"type":"array","items":{"pattern":"a"},"maxItems":0}""")["root-1"])
        assertRejected(
            """{"type":"array","items":false,"minItems":1}""",
            "minItems (1) is more than the 0 'prefixItems' that 'items: false' allows",
        )
    }

    @Test
    fun mapObjectsWithoutExplicitType() {
        val g = rules("""{"additionalProperties":{"type":"integer"}}""")
        assertEquals("""string ":" space integer""", g["root-kv"])
        assertEquals(""""{" space ( root-kv ( "," space root-kv )* )? "}" space""", g["root-1"])
        assertEquals("""string ":" space value""", rules("""{"type":"object","additionalProperties":true}""")["root-kv"])
    }

    @Test
    fun keywordsThatRestrictNothingImplyNoType() {
        for (keyword in listOf(
            """"additionalProperties":true""",
            """"additionalProperties":{}""",
            """"items":true""",
            """"items":{}""",
            """"properties":{}""",
        )) {
            assertEquals("value", rules("{$keyword}")["root"], keyword)
        }
        val payload = rules("""{"type":"object","properties":{"payload":{"items":{}}},"required":["payload"]}""")
        assertEquals(""""\"payload\"" space ":" space value""", payload["root-payload-kv"])
        // Next to a keyword that does restrict, the type of that one counts.
        assertEquals(
            """"[" space ( boolean ( "," space boolean )* )? "]" space""",
            rules("""{"additionalProperties":true,"items":{"type":"boolean"}}""")["root-1"],
        )
        assertEquals(""""{" space "}" space""", rules("""{"properties":{},"additionalProperties":false}""")["root-1"])
    }

    @Test
    fun oneOfConstAndNullableTypeLists() {
        assertEquals("""integer | "\"x\"" space""", rules("""{"oneOf":[{"type":"integer"},{"const":"x"}]}""")["root-1"])
        assertEquals(""""1.5e2" space""", rules("""{"const":1.5e2}""")["root"])
        // Sibling keywords apply to every member of a type list.
        val g = rules("""{"type":["string","null"],"maxLength":3}""")
        assertEquals("root-0 | null", g["root-1"])
        assertEquals(""""\"" char{0,3} "\"" space""", g["root-0"])
    }

    @Test
    fun refsResolveIntoArraysAndUnescapeJsonPointerTokens() {
        val g = rules("""{"defs":[{"type":"integer"},{"type":"boolean"}],"${d}ref":"#/defs/1"}""")
        assertEquals("ref-1", g["root"])
        assertEquals("boolean", g["ref-1"])

        // RFC 6901: "~1" is '/', "~0" is '~'.
        val escaped = rules(
            """{"defs":{"a/b":{"type":"null"},"c~d":{"type":"string"}},
               "properties":{"x":{"${d}ref":"#/defs/a~1b"},"y":{"${d}ref":"#/defs/c~0d"}},"required":["x","y"]}""",
        )
        assertEquals("null", escaped["ref-a-1b"])
        assertEquals("string", escaped["ref-c-0d"])
        assertEquals(""""\"x\"" space ":" space ref-a-1b""", escaped["root-x-kv"])
        assertEquals(""""\"y\"" space ":" space ref-c-0d""", escaped["root-y-kv"])
    }

    @Test
    fun aRefUsedTwiceIsConvertedOnceAndDistinctTargetsWithTheSameNameAreUniquified() {
        val shared = rules(
            """{"${d}defs":{"n":{"type":"number"}},"properties":{"a":{"${d}ref":"#/${d}defs/n"},"b":{"${d}ref":"#/${d}defs/n"}}}""",
        )
        assertEquals("number", shared["ref-n"])
        assertTrue(shared.getValue("root-a-kv").endsWith(" ref-n"))
        assertTrue(shared.getValue("root-b-kv").endsWith(" ref-n"))
        assertFalse("ref-n-1" in shared)

        val clash = rules(
            """{"${d}defs":{"p":{"x":{"type":"integer"}},"q":{"x":{"type":"string"}}},
               "properties":{"a":{"${d}ref":"#/${d}defs/p/x"},"b":{"${d}ref":"#/${d}defs/q/x"}}}""",
        )
        assertEquals("integer", clash["ref-x"])
        assertEquals("string", clash["ref-x-1"])
    }

    @Test
    fun badRefsAreRejected() {
        assertRejected("""{"${d}ref":5}""", "'${d}ref' must be a string")
        assertRejected("""{"defs":[{}],"${d}ref":"#/defs/x"}""", "'${d}ref' target '#/defs/x' does not exist")
        assertRejected("""{"defs":[{}],"${d}ref":"#/defs/1"}""", "'${d}ref' target '#/defs/1' does not exist")
        assertRejected("""{"n":1,"${d}ref":"#/n/0"}""", "'${d}ref' target '#/n/0' does not exist")
    }

    @Test
    fun identicalRulesAreSharedAndClashingNamesUniquified() {
        // "x_y" and "x-y" map to the same rule name: the identical enum body is reused, the different kv bodies are not.
        val g = rules("""{"properties":{"x_y":{"enum":[1]},"x-y":{"enum":[1]}}}""")
        assertEquals(""""1" space""", g["root-x-y"])
        assertFalse("root-x-y-1" in g)
        assertEquals(""""\"x_y\"" space ":" space root-x-y""", g["root-x-y-kv"])
        assertEquals(""""\"x-y\"" space ":" space root-x-y""", g["root-x-y-kv-1"])
        assertEquals("""root-x-y-kv ( "," space root-x-y-kv-1 )? | root-x-y-kv-1""", g["root-rest-0"])
        assertEquals(""""{" space ( root-rest-0 )? "}" space""", g["root-1"])
    }

    @Test
    fun allOfFollowsRefsAndNestedAllOf() {
        val schema = """
            {"${d}defs":{"base":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}},
             "allOf":[{"${d}ref":"#/${d}defs/base"},{"allOf":[{"properties":{"name":{"type":"string"}}}]}]}
        """
        val g = rules(schema)
        assertEquals(""""{" space root-id-kv ( "," space root-name-kv )? "}" space""", g["root-1"])
        assertEquals(""""\"name\"" space ":" space string""", g["root-name-kv"])
    }

    @Test
    fun allOfRejectsNonObjectComponents() {
        assertRejected("""{"allOf":[1]}""", "'allOf' items must be object schemas")
        assertRejected("""{"allOf":[{"type":"string"}]}""", "'allOf' is only supported for object schemas")
        assertRejected("""{"allOf":[{"required":[1]}]}""", "bad 'required'")
        assertRejected("""{"allOf":[{"${d}ref":1}]}""", "'${d}ref' must be a string")
    }

    /** `"type": ["object"]` means `"type": "object"`, also when it narrows an `anyOf` alternative. */
    @Test
    fun allOfAcceptsObjectAsAOneElementTypeArray() {
        val allOf = """"allOf":[{"type":["object"],"properties":{"a":{"type":"string"}}}]"""
        assertEquals(rules("""{"type":"object",$allOf}"""), rules("""{"type":["object"],$allOf}"""))
        assertEquals(rules("""{"type":"object","anyOf":[{$allOf}]}"""), rules("""{"type":["object"],"anyOf":[{$allOf}]}"""))
        for (type in listOf("""["string"]""", """["object","null"]""")) {
            assertRejected("""{"type":$type,$allOf}""", "'allOf' is only supported for object schemas")
        }
    }

    @Test
    fun allOfRefsMustBeLocal() {
        // Resolved as a pointer, "defs/x" would find the root's "defs" member: it must be refused as `$ref` is elsewhere.
        val schema = """{"defs":{"x":{"properties":{"a":{"type":"string"}}}},"allOf":[{"${d}ref":"defs/x"}]}"""
        assertRejected(schema, "only local '${d}ref's (\"#/...\") are supported, was 'defs/x'")
        assertRejected(
            """{"defs":{"x":{}},"${d}ref":"defs/x","allOf":[{}]}""",
            "only local '${d}ref's (\"#/...\") are supported, was 'defs/x'",
        )
    }

    @Test
    fun allOfAbsorbsEachSharedRefTargetOnce() {
        // D(i) = allOf [D(i-1), D(i-1)]: expanding every reference again would take 2^30 steps (within the nesting limit).
        val defs = (1..30).joinToString(",") { i ->
            val prev = """{"${d}ref":"#/${d}defs/D${i - 1}"}"""
            """"D$i":{"allOf":[$prev,$prev]}"""
        }
        val schema = """{"${d}defs":{"D0":{"properties":{"a":{"type":"string"}}},$defs},"allOf":[{"${d}ref":"#/${d}defs/D30"}]}"""
        assertEquals(""""\"a\"" space ":" space string""", rules(schema)["root-a-kv"])
        // A reference cycle inside `allOf` terminates too.
        val a = """{"allOf":[{"${d}ref":"#/${d}defs/A"}],"properties":{"a":{"type":"string"}}}"""
        val cycle = """{"${d}defs":{"A":$a},"allOf":[{"${d}ref":"#/${d}defs/A"}]}"""
        assertEquals(""""\"a\"" space ":" space string""", rules(cycle)["root-a-kv"])
    }

    @Test
    fun requiredWithoutPropertiesIsRejectedRatherThanIgnored() {
        assertRejected("""{"type":"object","required":["name"]}""", "required properties without a schema: name")
        assertRejected("""{"required":["a"],"additionalProperties":{"type":"integer"}}""", "required properties without a schema: a")
        assertRejected("""{"allOf":[{"required":["a"]}]}""", "required properties without a schema: a")
        assertEquals(""""{" space "}" space""", rules("""{"type":"object","required":[],"additionalProperties":false}""")["root-1"])
    }

    @Test
    fun allOfComponentKeywordsThatCannotBeMergedAreRejected() {
        val a = """{"properties":{"a":{"type":"string"}}}"""
        assertRejected("""{"allOf":[$a,{"not":{"required":["a"]}}]}""", "keyword 'not' is not supported")
        assertRejected("""{"allOf":[{"properties":{"a":{"type":"string"}},"pattern":"x"}]}""", "keyword 'pattern' is not supported")
        assertRejected("""{"allOf":[{"${d}ref":"#/${d}defs/n"}],"${d}defs":{"n":{"if":{}}}}""", "keyword 'if' is not supported")
        for (k in listOf("anyOf", "oneOf")) {
            assertRejected("""{"allOf":[$a,{"$k":[{"required":["a"]}]}]}""", "keyword '$k' is not supported inside 'allOf'")
        }
        assertRejected("""{"allOf":[$a,{"enum":[{"a":"x"}]}]}""", "keyword 'enum' is not supported inside 'allOf'")
        assertRejected("""{"allOf":[$a,{"const":{"a":"x"}}]}""", "keyword 'const' is not supported inside 'allOf'")
        assertRejected(
            """{"allOf":[{"additionalProperties":{"type":"integer"}}]}""",
            "keyword 'additionalProperties' is not supported inside 'allOf' unless it is a boolean",
        )
    }

    @Test
    fun allOfNextToAnotherCombinatorOrLiteralIsRejectedRatherThanDropped() {
        val b = """[{"properties":{"b":{"type":"string"}},"required":["b"]}]"""
        val a = """{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"""
        assertRejected("""{"anyOf":[$a,{"type":"null"}],"allOf":$b}""", "keyword 'anyOf' is not supported inside 'allOf'")
        assertRejected("""{"oneOf":[$a],"allOf":$b}""", "keyword 'oneOf' is not supported inside 'allOf'")
        assertRejected("""{"enum":[{"a":"x"}],"allOf":$b}""", "keyword 'enum' is not supported inside 'allOf'")
        assertRejected("""{"const":{"a":"x"},"allOf":$b}""", "keyword 'const' is not supported inside 'allOf'")
        // A sibling `$ref` is merged with the `allOf` components instead of replacing them.
        val g = rules("""{"${d}defs":{"a":$a},"${d}ref":"#/${d}defs/a","allOf":$b}""")
        assertEquals(""""{" space root-a-kv "," space root-b-kv "}" space""", g["root-1"])
    }

    @Test
    fun unenforceableObjectAndArrayKeywordsAreRejectedUnlessTheyAcceptEverything() {
        val objectKeywords =
            listOf("minProperties", "maxProperties", "propertyNames", "dependentRequired", "dependencies", "unevaluatedProperties")
        for (keyword in objectKeywords) {
            val schema = """{"type":"object","properties":{"a":{"type":"string"}},"$keyword":1}"""
            assertRejected(schema, "keyword '$keyword' is not supported")
            assertRejected("""{"allOf":[$schema]}""", "keyword '$keyword' is not supported")
        }
        for (keyword in listOf("uniqueItems", "contains", "minContains", "maxContains", "unevaluatedItems")) {
            assertRejected("""{"type":"array","items":{"type":"integer"},"$keyword":true}""", "keyword '$keyword' is not supported")
        }
        // Values every instance satisfies are allowed.
        val array = rules("""{"type":"array","items":{"type":"integer"}}""")
        assertEquals(array, rules("""{"type":"array","items":{"type":"integer"},"uniqueItems":false}"""))
        val obj = rules("""{"type":"object","properties":{"a":{"type":"string"}}}""")
        assertEquals(obj, rules("""{"type":"object","properties":{"a":{"type":"string"}},"minProperties":0}"""))
    }

    @Test
    fun allOfRejectsConflictingPropertiesAndClosedComponentsThatForbidOtherComponents() {
        assertRejected(
            """{"allOf":[{"properties":{"a":{"type":"string"}}},{"properties":{"a":{"type":"integer"}}}]}""",
            "property 'a' is defined differently by more than one 'allOf' component",
        )
        assertRejected(
            """{"allOf":[{"properties":{"a":{"type":"string"}},"additionalProperties":false},{"properties":{"b":{"type":"string"}}}]}""",
            "'additionalProperties: false' in an 'allOf' component forbids properties of other components: b",
        )
        assertRejected(
            """{"additionalProperties":false,"allOf":[{"properties":{"a":{"type":"string"}}}]}""",
            "'additionalProperties: false' in an 'allOf' component forbids properties of other components: a",
        )
        // The same property schema twice, and a closed component declaring every merged property, still merge.
        val closed = """{"properties":{"a":{"type":"string"},"b":{}},"additionalProperties":false}"""
        val g = rules("""{"allOf":[$closed,{"properties":{"a":{"type":"string"}},"required":["a"]}]}""")
        assertEquals(""""{" space root-a-kv ( "," space root-b-kv )? "}" space""", g["root-1"])
    }

    @Test
    fun allOfKeepsAnnotationsAndBooleanAdditionalProperties() {
        val annotated = """
            {"allOf":[{"title":"A","description":"d","${d}comment":"c","examples":[{"a":1}],"default":{},
                       "properties":{"a":{"type":"integer"}},"additionalProperties":true}]}
        """
        assertEquals(""""{" space ( root-a-kv )? "}" space""", rules(annotated)["root-1"])
        // A property-less merge with `additionalProperties: false` stays closed instead of becoming a free-form map.
        assertEquals(""""{" space "}" space""", rules("""{"allOf":[{"type":"object","additionalProperties":false}]}""")["root-1"])
    }

    @Test
    fun schemaNestingIsLimitedTo64Levels() {
        fun nestedArrays(n: Int): String = if (n == 0) "{}" else """{"type":"array","items":${nestedArrays(n - 1)}}"""
        // The root is depth 0, so 64 nested `items` put the innermost schema at the deepest allowed depth.
        val deepest = rules(nestedArrays(64))["root" + "-item".repeat(63)]
        assertEquals(""""[" space ( value ( "," space value )* )? "]" space""", deepest)
        assertRejected(nestedArrays(65), "schema nesting deeper than 64")

        fun nestedAllOf(n: Int): String = if (n == 0) """{"properties":{"a":{}}}""" else """{"allOf":[${nestedAllOf(n - 1)}]}"""
        assertEquals(""""{" space ( root-a-kv )? "}" space""", rules(nestedAllOf(64))["root-1"])
        assertRejected(nestedAllOf(65), "allOf nesting deeper than 64")
    }

    @Test
    fun literalAndNameHelpers() {
        assertEquals(""""\r\t\x7F\x1F"""", JsonSchemaToGbnf.gbnfLiteral("\r\t\u007F\u001F"))
        assertEquals("\"é\"", JsonSchemaToGbnf.gbnfLiteral("é"), "non-ASCII passes through")
        assertEquals("rule", JsonSchemaToGbnf.ruleName(""))
        assertEquals("a-b-C9", JsonSchemaToGbnf.ruleName("a b_C9"))
        assertEquals("{1,3}", JsonSchemaToGbnf.repetition(1, 3))
        assertEquals("{0}", JsonSchemaToGbnf.repetition(0, 0))
    }
}
