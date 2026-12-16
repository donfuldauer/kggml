package com.donfuldauer.kggml.llama.grammar

import com.donfuldauer.kggml.core.InvalidInputException

/**
 * Converts a JSON Schema into a llama.cpp GBNF grammar whose language is the set of (compact, lightly
 * whitespaced) JSON documents valid against the schema. Modelled on llama.cpp's `json-schema-to-grammar`, with the
 * same primitive rules, reimplemented in common Kotlin so it works identically on every platform.
 *
 * See [com.donfuldauer.kggml.llama.LlamaGrammar.jsonSchema] for the supported keywords.
 */
internal object JsonSchemaToGbnf {
    /** Keywords that restrict the accepted language in ways this converter cannot express: rejected, never ignored. */
    private val UNSUPPORTED = listOf(
        "pattern", "patternProperties", "not", "if", "then", "else", "dependentSchemas", "dependentRequired", "dependencies",
        "minProperties", "maxProperties", "propertyNames", "unevaluatedProperties", "uniqueItems", "contains", "minContains",
        "maxContains", "unevaluatedItems",
    )

    /** Values of [UNSUPPORTED] keywords that accept every instance, so they are allowed (e.g. `uniqueItems: false`). */
    private fun isNoOp(keyword: String, value: Json): Boolean = when (keyword) {
        "uniqueItems" -> value == Json.Bool(false)
        "minProperties" -> (value as? Json.Num)?.asLong == 0L
        else -> false
    }

    /**
     * Keywords that restrict the accepted language which [visit][Converter.visit] honours but an `allOf` merge cannot:
     * rejected inside `allOf` components, never dropped. (Array and string keywords are irrelevant to the merged object.)
     */
    private val UNMERGEABLE_IN_ALL_OF = listOf("anyOf", "oneOf", "enum", "const")

    /**
     * @throws InvalidInputException if [schema] is not valid JSON, is not a schema, or uses an unsupported keyword.
     */
    fun convert(schema: String): String {
        val root = try {
            Json.parse(schema)
        } catch (e: JsonException) {
            throw InvalidInputException("JSON schema is not valid JSON: ${e.message}", e)
        }
        return try {
            Converter(root).run()
        } catch (e: SchemaException) {
            throw InvalidInputException("Unsupported JSON schema: ${e.message}", e)
        }
    }

    /** Quotes [text] as a GBNF string literal. */
    fun gbnfLiteral(text: String): String = buildString {
        append('"')
        for (c in text) {
            when {
                c == '"' -> append("\\\"")
                c == '\\' -> append("\\\\")
                c == '\n' -> append("\\n")
                c == '\r' -> append("\\r")
                c == '\t' -> append("\\t")
                c < ' ' || c == '\u007F' -> append("\\x").append(c.code.toString(16).uppercase().padStart(2, '0'))
                else -> append(c)
            }
        }
        append('"')
    }

    /** A GBNF rule name (`[a-zA-Z0-9-]+`) derived from [hint]. */
    fun ruleName(hint: String): String {
        val name = hint.map { if (it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '-') it else '-' }.joinToString("")
        return name.ifEmpty { "rule" }
    }

    /** Primitive rules (name -> body), shared with llama.cpp's converter. */
    internal val PRIMITIVES: Map<String, String> = linkedMapOf(
        "space" to """| " " | "\n" [ \t]{0,20}""",
        "boolean" to """("true" | "false") space""",
        "null" to """"null" space""",
        "integral-part" to """[0] | [1-9] [0-9]{0,15}""",
        "decimal-part" to """[0-9]{1,16}""",
        "integer" to """("-"? integral-part) space""",
        "number" to """("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)? space""",
        "char" to """[^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})""",
        "string" to """"\"" char* "\"" space""",
        "value" to """object | array | string | number | boolean | null""",
        "object" to """"{" space ( string ":" space value ("," space string ":" space value)* )? "}" space""",
        "array" to """"[" space ( value ("," space value)* )? "]" space""",
    )

    private val PRIMITIVE_DEPS: Map<String, List<String>> = mapOf(
        "integer" to listOf("integral-part"),
        "number" to listOf("integral-part", "decimal-part"),
        "string" to listOf("char"),
        "value" to listOf("object", "array", "string", "number", "boolean", "null"),
        "object" to listOf("string", "value"),
        "array" to listOf("value"),
    )

    private class SchemaException(message: String) : Exception(message)

    private class Converter(private val rootSchema: Json) {
        private val rules = LinkedHashMap<String, String>()
        private val refRules = HashMap<String, String>()

        fun run(): String {
            usePrimitive("space")
            val expr = visit(rootSchema, "root", depth = 0)
            val out = StringBuilder()
            out.append("root ::= ").append(expr).append('\n')
            for ((name, body) in rules) if (name != "root") out.append(name).append(" ::= ").append(body).append('\n')
            return out.toString()
        }

        private fun fail(message: String): Nothing = throw SchemaException(message)

        @IgnorableReturnValue
        private fun usePrimitive(name: String): String {
            if (name !in rules) {
                rules[name] = PRIMITIVES.getValue(name)
                PRIMITIVE_DEPS[name]?.forEach(::usePrimitive)
            }
            return name
        }

        /** Registers rule [hint] = [body], reusing an identical rule and uniquifying clashing names. */
        private fun addRule(hint: String, body: String): String {
            val base = ruleName(hint)
            var name = base
            var n = 1
            while (true) {
                val existing = rules[name]
                if (existing == null && name !in PRIMITIVES && name != "root") {
                    rules[name] = body
                    return name
                }
                if (existing == body) return name
                name = "$base-${n++}"
            }
        }

        /** Claims a fresh rule name for [hint] (never shared with an existing rule). */
        private fun reserveName(hint: String): String {
            val base = ruleName(hint)
            var name = base
            var n = 1
            while (name in rules || name in PRIMITIVES || name == "root") name = "$base-${n++}"
            rules[name] = PENDING
            return name
        }

        /** Returns a GBNF expression matching [schema] (a rule name or literal). */
        fun visit(schema: Json, hint: String, depth: Int): String {
            if (depth > MAX_DEPTH) fail("schema nesting deeper than $MAX_DEPTH")
            when (schema) {
                is Json.Bool -> return if (schema.value) usePrimitive("value") else fail("'false' schema accepts nothing")
                is Json.Obj -> {}
                else -> fail("a schema must be an object or a boolean")
            }
            rejectUnsupported(schema)

            // Before the keywords below return: the schema holding `allOf` is merged as one of its components, so a
            // sibling `$ref` is merged too and a sibling `anyOf` / `oneOf` / `enum` / `const` is rejected, never dropped.
            schema["allOf"]?.let { return visitObject(mergeAllOf(schema, depth), hint, depth) }
            schema["\$ref"]?.let { ref -> return visitRef(ref, depth) }
            schema["const"]?.let { return literal(it) }
            schema["enum"]?.let { e ->
                val values = (e as? Json.Arr)?.items ?: fail("'enum' must be an array")
                if (values.isEmpty()) fail("'enum' must not be empty")
                return addRule(hint, values.joinToString(" | ") { literal(it) })
            }
            (schema["anyOf"] ?: schema["oneOf"])?.let { alts ->
                val items = (alts as? Json.Arr)?.items ?: fail("'anyOf' / 'oneOf' must be an array")
                if (items.isEmpty()) fail("'anyOf' / 'oneOf' must not be empty")
                return addRule(hint, items.mapIndexed { i, s -> visit(s, "$hint-$i", depth + 1) }.joinToString(" | "))
            }

            return when (val type = schema["type"]) {
                null -> when {
                    schema["properties"] != null || schema["additionalProperties"] != null -> visitObject(schema, hint, depth)
                    schema["items"] != null || schema["prefixItems"] != null -> visitArray(schema, hint, depth)
                    else -> usePrimitive("value")
                }
                is Json.Arr -> {
                    if (type.items.isEmpty()) fail("'type' must not be empty")
                    val alts = type.items.mapIndexed { i, t ->
                        visit(Json.Obj(LinkedHashMap(schema.members).apply { put("type", t) }), "$hint-$i", depth + 1)
                    }
                    addRule(hint, alts.joinToString(" | "))
                }
                is Json.Str -> when (type.value) {
                    "object" -> visitObject(schema, hint, depth)
                    "array" -> visitArray(schema, hint, depth)
                    "string" -> visitString(schema, hint)
                    "number" -> usePrimitive("number")
                    "integer" -> usePrimitive("integer")
                    "boolean" -> usePrimitive("boolean")
                    "null" -> usePrimitive("null")
                    else -> fail("unknown type '${type.value}'")
                }
                else -> fail("'type' must be a string or an array of strings")
            }
        }

        private fun rejectUnsupported(schema: Json.Obj) {
            for (k in UNSUPPORTED) {
                val v = schema[k]
                if (v != null && !isNoOp(k, v)) fail("keyword '$k' is not supported")
            }
        }

        private fun visitRef(ref: Json, depth: Int): String {
            val path = localRefPath(ref)
            refRules[path]?.let { return it }
            val target = resolvePointer(path)
            val name = reserveName("ref-" + path.substringAfterLast('/'))
            refRules[path] = name // registered before visiting so recursive schemas terminate
            rules[name] = visit(target, name, depth + 1)
            return name
        }

        /** The JSON pointer of `$ref` value [ref]; only local references (`#/...`) are supported. */
        private fun localRefPath(ref: Json): String {
            val path = (ref as? Json.Str)?.value ?: fail("'\$ref' must be a string")
            if (!path.startsWith("#/")) fail("only local '\$ref's (\"#/...\") are supported, was '$path'")
            return path
        }

        private fun resolvePointer(path: String): Json {
            var node: Json = rootSchema
            for (raw in path.removePrefix("#/").split('/')) {
                val key = raw.replace("~1", "/").replace("~0", "~")
                node = when (node) {
                    is Json.Obj -> node[key]
                    is Json.Arr -> key.toIntOrNull()?.let { node.items.getOrNull(it) }
                    else -> null
                } ?: fail("'\$ref' target '$path' does not exist")
            }
            return node
        }

        /**
         * Merges the object components of `allOf` (and the schema's own properties) into one object schema. Keywords of
         * a component that restrict the accepted language but cannot be merged are rejected, never dropped;
         * annotations (`title`, `description`, ...) are ignored as [visit] ignores them. A property defined differently by
         * two components, and `additionalProperties: false` in a component that does not declare every merged property
         * (which would forbid the others), are rejected too.
         */
        private fun mergeAllOf(schema: Json.Obj, depth: Int): Json.Obj {
            val properties = LinkedHashMap<String, Json>()
            val required = LinkedHashSet<String>()
            val closedBy = ArrayList<Set<String>>() // own property names of each component with additionalProperties false
            // Merging a component twice changes nothing, so each `$ref` target is absorbed once: shared targets cost no
            // repeated (exponential) work, and a reference cycle ends here.
            val absorbedRefs = HashSet<String>()
            fun absorb(s: Json, level: Int) {
                if (level > MAX_DEPTH) fail("allOf nesting deeper than $MAX_DEPTH")
                val obj = s as? Json.Obj ?: fail("'allOf' items must be object schemas")
                closedComponentProperties(obj)?.let(closedBy::add)
                obj["\$ref"]?.let { r ->
                    val path = localRefPath(r)
                    if (absorbedRefs.add(path)) absorb(resolvePointer(path), level + 1)
                }
                (obj["allOf"] as? Json.Arr)?.items?.forEach { absorb(it, level + 1) }
                val type = obj["type"]
                if (type != null && type != Json.Str("object")) fail("'allOf' is only supported for object schemas")
                (obj["properties"] as? Json.Obj)?.members?.let { mergeAllOfProperties(properties, it) }
                (obj["required"] as? Json.Arr)?.items?.forEach { required += (it as? Json.Str)?.value ?: fail("bad 'required'") }
            }
            absorb(schema, depth)
            for (own in closedBy) rejectForbiddenProperties(own, properties.keys)
            val merged = linkedMapOf<String, Json>(
                "type" to Json.Str("object"),
                "properties" to Json.Obj(properties),
                "required" to Json.Arr(required.map(Json::Str)),
            )
            if (closedBy.isNotEmpty()) merged["additionalProperties"] = Json.Bool(false)
            return Json.Obj(merged)
        }

        /** Adds a component's [members] to [properties]; a name already defined by another schema is rejected. */
        private fun mergeAllOfProperties(properties: MutableMap<String, Json>, members: Map<String, Json>) {
            for ((key, propSchema) in members) {
                val previous = properties.put(key, propSchema)
                if (previous != null && previous != propSchema) {
                    fail("property '$key' is defined differently by more than one 'allOf' component")
                }
            }
        }

        /** Rejects merged [properties] that an `allOf` component with `additionalProperties: false` and [own] ones forbids. */
        private fun rejectForbiddenProperties(own: Set<String>, properties: Set<String>) {
            val forbidden = properties - own
            if (forbidden.isNotEmpty()) {
                val names = forbidden.joinToString()
                fail("'additionalProperties: false' in an 'allOf' component forbids properties of other components: $names")
            }
        }

        /**
         * Rejects the keywords of `allOf` component [obj] that restrict the language but cannot be merged; returns its
         * own property names if it sets `additionalProperties: false`, else `null`.
         */
        private fun closedComponentProperties(obj: Json.Obj): Set<String>? {
            rejectUnsupported(obj)
            for (k in UNMERGEABLE_IN_ALL_OF) if (obj[k] != null) fail("keyword '$k' is not supported inside 'allOf'")
            return when (obj["additionalProperties"]) {
                null, Json.Bool(true) -> null
                Json.Bool(false) -> (obj["properties"] as? Json.Obj)?.members?.keys.orEmpty().toSet()
                else -> fail("keyword 'additionalProperties' is not supported inside 'allOf' unless it is a boolean")
            }
        }

        private fun visitObject(schema: Json.Obj, hint: String, depth: Int): String {
            val properties = when (val p = schema["properties"]) {
                null -> emptyMap()
                is Json.Obj -> p.members
                else -> fail("'properties' must be an object")
            }
            val required = when (val r = schema["required"]) {
                null -> emptySet()
                is Json.Arr -> r.items.map { (it as? Json.Str)?.value ?: fail("'required' must contain strings") }.toSet()
                else -> fail("'required' must be an array")
            }
            val missing = required - properties.keys
            if (missing.isNotEmpty()) fail("required properties without a schema: ${missing.joinToString()}")
            usePrimitive("space")
            if (properties.isEmpty()) {
                val additional = schema["additionalProperties"]
                if (additional == Json.Bool(false)) return addRule(hint, """"{" space "}" space""")
                val valueExpr = if (additional is Json.Obj) visit(additional, "$hint-value", depth + 1) else usePrimitive("value")
                usePrimitive("string")
                val kv = addRule("$hint-kv", """string ":" space $valueExpr""")
                return addRule(hint, """"{" space ( $kv ( "," space $kv )* )? "}" space""")
            }

            val kvs = properties.entries.map { (key, propSchema) ->
                val valueExpr = visit(propSchema, "$hint-$key", depth + 1)
                key to addRule("$hint-$key-kv", "${gbnfLiteral(Json.encode(Json.Str(key)))} space \":\" space $valueExpr")
            }
            val req = kvs.filter { it.first in required }.map { it.second }
            val opt = kvs.filter { it.first !in required }.map { it.second }

            // Optional properties in declared order, any subset: R(i) = kv_i ("," space R(i+1))? | R(i+1).
            var rest: String? = null
            for (i in opt.indices.reversed()) {
                val next = rest
                rest = if (next == null) {
                    opt[i]
                } else {
                    addRule("$hint-rest-$i", "${opt[i]} ( \",\" space $next )? | $next")
                }
            }
            val body = StringBuilder("\"{\" space ")
            if (req.isNotEmpty()) {
                body.append(req.joinToString(" \",\" space "))
                if (rest != null) body.append(" ( \",\" space ").append(rest).append(" )?")
            } else if (rest != null) {
                body.append("( ").append(rest).append(" )?")
            }
            body.append(" \"}\" space")
            return addRule(hint, body.toString())
        }

        private fun visitArray(schema: Json.Obj, hint: String, depth: Int): String {
            usePrimitive("space")
            (schema["prefixItems"] as? Json.Arr)?.let { tuple ->
                val items = tuple.items.mapIndexed { i, s -> visit(s, "$hint-tuple-$i", depth + 1) }
                val inner = if (items.isEmpty()) "" else items.joinToString(" \",\" space ") + " "
                return addRule(hint, "\"[\" space $inner\"]\" space")
            }
            val item = when (val items = schema["items"]) {
                null -> usePrimitive("value")
                else -> visit(items, "$hint-item", depth + 1)
            }
            val min = intKeyword(schema, "minItems") ?: 0
            val max = intKeyword(schema, "maxItems")
            if (max != null && max < min) fail("maxItems ($max) < minItems ($min)")
            if (max == 0) return addRule(hint, """"[" space "]" space""")
            val more = "( \",\" space $item )"
            val body = if (min == 0) {
                "\"[\" space ( $item ${more}${repetition(0, max?.minus(1))} )? \"]\" space"
            } else {
                "\"[\" space $item ${more}${repetition(min - 1, max?.minus(1))} \"]\" space"
            }
            return addRule(hint, body)
        }

        private fun visitString(schema: Json.Obj, hint: String): String {
            val min = intKeyword(schema, "minLength") ?: 0
            val max = intKeyword(schema, "maxLength")
            if (min == 0 && max == null) return usePrimitive("string")
            if (max != null && max < min) fail("maxLength ($max) < minLength ($min)")
            usePrimitive("char")
            return addRule(hint, "\"\\\"\" char${repetition(min, max)} \"\\\"\" space")
        }

        private fun intKeyword(schema: Json.Obj, key: String): Int? {
            val v = schema[key] ?: return null
            val n = (v as? Json.Num)?.asLong ?: fail("'$key' must be an integer")
            if (n < 0 || n > MAX_REPETITION) fail("'$key' must be in 0..$MAX_REPETITION, was $n")
            return n.toInt()
        }

        private fun literal(value: Json): String {
            usePrimitive("space")
            return "${gbnfLiteral(Json.encode(value))} space"
        }
    }

    /** GBNF repetition suffix for `min..max` occurrences (`max == null`: unbounded). */
    internal fun repetition(min: Int, max: Int?): String = when {
        max == null && min == 0 -> "*"
        max == null && min == 1 -> "+"
        max == null -> "{$min,}"
        min == max -> "{$min}"
        else -> "{$min,$max}"
    }

    private const val PENDING = "\"\"" // placeholder body while a \$ref target is being converted
    private const val MAX_DEPTH = 64
    private const val MAX_REPETITION = 4096L
}
