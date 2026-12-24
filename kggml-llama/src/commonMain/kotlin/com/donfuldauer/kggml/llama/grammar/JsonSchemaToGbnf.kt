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
        "maxContains", "unevaluatedItems", "\$dynamicRef", "\$recursiveRef",
    )

    /** Values of restricting keywords that accept every instance, so they are allowed (e.g. `uniqueItems: false`). */
    private fun isNoOp(keyword: String, value: Json): Boolean = when (keyword) {
        "uniqueItems" -> value == Json.Bool(false)
        "minProperties", "minItems", "minLength" -> (value as? Json.Num)?.asLong == 0L
        "additionalProperties", "items" -> value == Json.Bool(true) || (value as? Json.Obj)?.members?.isEmpty() == true
        "properties" -> (value as? Json.Obj)?.members?.isEmpty() == true
        "required", "prefixItems" -> (value as? Json.Arr)?.items?.isEmpty() == true
        else -> false
    }

    /** Keywords that restrict only the instances of one type, with that type. */
    private val TYPE_KEYWORDS = mapOf(
        "properties" to "object", "required" to "object", "additionalProperties" to "object",
        "items" to "array", "prefixItems" to "array", "minItems" to "array", "maxItems" to "array",
        "minLength" to "string", "maxLength" to "string",
    )

    /** Keywords whose grammar replaces the one of the schema holding them. */
    private val REPLACING = listOf("\$ref", "const", "enum", "anyOf", "oneOf")

    private val TYPES = setOf("object", "array", "string", "number", "integer", "boolean", "null")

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
            schema["\$ref"]?.let { ref -> return visitRefWithSiblings(schema, ref, depth) }
            if (schema["const"] != null || schema["enum"] != null) return visitLiterals(schema, hint)
            if (schema["anyOf"] != null || schema["oneOf"] != null) return visitAlternatives(schema, hint, depth)

            return when (val type = schema["type"]) {
                null -> when (impliedType(schema)) {
                    "object" -> visitObject(schema, hint, depth)
                    "array" -> visitArray(schema, hint, depth)
                    "string" -> visitString(schema, hint)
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

        /** The type a schema without `type` describes, judged by its type-specific keywords; `null`: any value. */
        private fun impliedType(schema: Json.Obj): String? {
            fun restricts(keyword: String) = schema[keyword]?.let { !isNoOp(keyword, it) } == true
            return when {
                restricts("properties") || restricts("additionalProperties") -> "object"
                restricts("items") || schema["prefixItems"] != null -> "array" // `prefixItems: []` is the empty array
                else -> TYPE_KEYWORDS.entries.firstOrNull { (k, _) -> restricts(k) }?.value
            }
        }

        /**
         * Rejects the keywords next to [keyword] that would be dropped because [keyword] alone defines the grammar.
         * Keywords that accept everything, or that restrict none of the [possible] types, change nothing: allowed.
         */
        private fun rejectSiblings(schema: Json.Obj, keyword: String, possible: Set<String>?) {
            for ((k, type) in TYPE_KEYWORDS) {
                val v = schema[k] ?: continue
                val restricts = !isNoOp(k, v) && (possible == null || type in possible)
                if (restricts) fail("keyword '$k' is not supported next to '$keyword'")
            }
            for (k in REPLACING) {
                if (k != keyword && schema[k] != null) fail("keyword '$k' is not supported next to '$keyword'")
            }
        }

        /** The type names of `type` value [type]. */
        private fun typeNames(type: Json): Set<String> {
            val names = when (type) {
                is Json.Str -> listOf(type)
                is Json.Arr -> type.items
                else -> emptyList()
            }.map { (it as? Json.Str)?.value ?: fail("'type' must be a string or an array of strings") }
            if (names.isEmpty()) {
                fail(if (type is Json.Arr) "'type' must not be empty" else "'type' must be a string or an array of strings")
            }
            names.firstOrNull { it !in TYPES }?.let { fail("unknown type '$it'") }
            return names.toSet()
        }

        private fun visitRefWithSiblings(schema: Json.Obj, ref: Json, depth: Int): String {
            val types = schema["type"]?.let(::typeNames)
            rejectSiblings(schema, "\$ref", types)
            val rule = visitRef(ref, depth)
            if (types != null && !acceptsOnly(Json.Obj(linkedMapOf("\$ref" to ref)), types, HashSet(), level = 0)) {
                fail("keyword 'type' is not supported next to '\$ref' unless the referenced schema accepts only that type")
            }
            return rule
        }

        /** Whether every value of the grammar of [schema] is of one of [types]; [seen] holds the `$ref`s already checked. */
        private fun acceptsOnly(schema: Json, types: Set<String>, seen: MutableSet<String>, level: Int): Boolean {
            if (level > MAX_DEPTH) fail("schema nesting deeper than $MAX_DEPTH")
            val obj = schema as? Json.Obj ?: return false
            val alternatives = (obj["anyOf"] ?: obj["oneOf"]) as? Json.Arr
            val literals = obj["const"]?.let(::listOf) ?: (obj["enum"] as? Json.Arr)?.items
            return when {
                obj["type"]?.let { type -> narrowTypes(typeNames(type), types) == typeNames(type) } == true -> true
                obj["allOf"] != null -> "object" in types
                obj["\$ref"] != null -> {
                    val path = localRefPath(obj.members.getValue("\$ref"))
                    !seen.add(path) || acceptsOnly(resolvePointer(path), types, seen, level + 1)
                }
                literals != null -> literals.all { isOfAnyType(it, types) }
                alternatives != null -> alternatives.items.all { acceptsOnly(it, types, seen, level + 1) }
                else -> obj["type"] == null && impliedType(obj) in types
            }
        }

        /** The types of [own] that [outer] also accepts (`integer` is a subset of `number`). */
        private fun narrowTypes(own: Set<String>, outer: Set<String>): Set<String> = own.mapNotNull { t ->
            when {
                t in outer || (t == "integer" && "number" in outer) -> t
                t == "number" && "integer" in outer -> "integer"
                else -> null
            }
        }.toSet()

        /** `const` / `enum`: the values that the sibling `type`, `minLength` and `maxLength` accept. */
        private fun visitLiterals(schema: Json.Obj, hint: String): String {
            val const = schema["const"]
            val keyword = if (const != null) "const" else "enum"
            val types = schema["type"]?.let(::typeNames)
            val values = literalValues(schema).filter { v ->
                (types == null || isOfAnyType(v, types)) && (v !is Json.Str || hasAcceptedLength(schema, v.value))
            }
            if (values.isEmpty()) fail("no '$keyword' value is accepted by the 'type', 'minLength' and 'maxLength' next to it")
            // String lengths are already checked, so only the keywords for objects and arrays among the values are left.
            val siblings = Json.Obj(LinkedHashMap(schema.members - "enum"))
            rejectSiblings(siblings, keyword, setOf("object", "array").filter { t -> values.any { isOfType(it, t) } }.toSet())
            return if (const != null) literal(const) else addRule(hint, values.joinToString(" | ") { literal(it) })
        }

        /** The value of `const`, which a sibling `enum` must contain, or the values of `enum`. */
        private fun literalValues(schema: Json.Obj): List<Json> {
            val const = schema["const"]
            val enum = schema["enum"]?.let { (it as? Json.Arr)?.items ?: fail("'enum' must be an array") }
            if (enum?.isEmpty() == true) fail("'enum' must not be empty")
            if (const != null && enum != null && const !in enum) fail("the 'const' value is not one of the 'enum' values")
            return const?.let(::listOf) ?: enum.orEmpty()
        }

        private fun isOfAnyType(value: Json, types: Set<String>): Boolean = types.any { isOfType(value, it) }

        private fun isOfType(value: Json, type: String): Boolean = when (value) {
            is Json.Obj -> type == "object"
            is Json.Arr -> type == "array"
            is Json.Str -> type == "string"
            is Json.Num -> type == "number" || (type == "integer" && value.asLong != null)
            is Json.Bool -> type == "boolean"
            Json.Null -> type == "null"
        }

        private fun hasAcceptedLength(schema: Json.Obj, value: String): Boolean {
            fun bound(key: String) = schema[key]?.let { (it as? Json.Num)?.asLong ?: fail("'$key' must be an integer") }
            val length = value.count { !it.isLowSurrogate() } // JSON Schema counts code points
            return length >= (bound("minLength") ?: 0) && length <= (bound("maxLength") ?: Long.MAX_VALUE)
        }

        /** `anyOf` / `oneOf`: the alternatives, each narrowed to the sibling `type`. */
        private fun visitAlternatives(schema: Json.Obj, hint: String, depth: Int): String {
            val keyword = if (schema["anyOf"] != null) "anyOf" else "oneOf"
            val items = (schema[keyword] as? Json.Arr)?.items ?: fail("'anyOf' / 'oneOf' must be an array")
            if (items.isEmpty()) fail("'anyOf' / 'oneOf' must not be empty")
            val type = schema["type"]
            rejectSiblings(schema, keyword, type?.let(::typeNames))
            val alternatives = if (type == null) items else items.map { narrowToType(it, type, keyword) }
            return addRule(hint, alternatives.mapIndexed { i, s -> visit(s, "$hint-$i", depth + 1) }.joinToString(" | "))
        }

        /** [schema], an alternative of [keyword], restricted to the values that are also of [type]. */
        private fun narrowToType(schema: Json, type: Json, keyword: String): Json {
            val members = when (schema) {
                is Json.Obj -> schema.members
                Json.Bool(true) -> emptyMap()
                else -> return schema // rejected by [visit]
            }
            val own = members["type"]?.let(::typeNames)
            val common = own?.let { narrowTypes(it, typeNames(type)) }
            if (common?.isEmpty() == true) {
                fail("the 'type' next to '$keyword' excludes an alternative of type ${own.joinToString()}")
            }
            val narrowed = when {
                common == null -> type
                common == own -> members.getValue("type")
                else -> common.singleOrNull()?.let(Json::Str) ?: Json.Arr(common.map(Json::Str))
            }
            return Json.Obj(LinkedHashMap(members).apply { put("type", narrowed) })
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
            val typeKeywords = LinkedHashSet<String>() // of all components, incl. `type`
            fun absorb(s: Json, level: Int) {
                if (level > MAX_DEPTH) fail("allOf nesting deeper than $MAX_DEPTH")
                val obj = s as? Json.Obj ?: fail("'allOf' items must be object schemas")
                closedComponentProperties(obj)?.let(closedBy::add)
                obj["\$ref"]?.let { r ->
                    val path = localRefPath(r)
                    if (absorbedRefs.add(path)) absorb(resolvePointer(path), level + 1)
                }
                obj["allOf"]?.let { a -> allOfComponents(a).forEach { absorb(it, level + 1) } }
                typeKeywords += obj.members.keys.filter { it == "type" || it in TYPE_KEYWORDS }
                obj["properties"]?.let { mergeAllOfProperties(properties, propertySchemas(it)) }
                obj["required"]?.let { required += requiredNames(it, notAString = "bad 'required'") }
            }
            absorb(schema, depth)
            rejectNonObjectAllOf(typeKeywords)
            for (own in closedBy) rejectForbiddenProperties(own, properties.keys)
            val merged = linkedMapOf<String, Json>(
                "type" to Json.Str("object"),
                "properties" to Json.Obj(properties),
                "required" to Json.Arr(required.map(Json::Str)),
            )
            if (closedBy.isNotEmpty()) merged["additionalProperties"] = Json.Bool(false)
            return Json.Obj(merged)
        }

        private fun allOfComponents(allOf: Json): List<Json> {
            val items = (allOf as? Json.Arr)?.items ?: fail("'allOf' must be an array")
            return items.ifEmpty { fail("'allOf' must not be empty") }
        }

        /**
         * Rejects array and string keywords among the merged components' [keywords] unless a component says that the
         * schema describes an object, for which they are irrelevant.
         */
        private fun rejectNonObjectAllOf(keywords: Set<String>) {
            if (keywords.any { it == "type" || TYPE_KEYWORDS[it] == "object" }) return
            keywords.firstOrNull()?.let { fail("keyword '$it' is not supported inside 'allOf': only object schemas are") }
        }

        private fun propertySchemas(properties: Json): Map<String, Json> =
            (properties as? Json.Obj)?.members ?: fail("'properties' must be an object")

        private fun requiredNames(required: Json, notAString: String): Set<String> {
            val names = (required as? Json.Arr)?.items ?: fail("'required' must be an array")
            return names.map { (it as? Json.Str)?.value ?: fail(notAString) }.toSet()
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
            val type = obj["type"]
            if (type != null && typeNames(type) != setOf("object")) fail("'allOf' is only supported for object schemas")
            for (k in UNMERGEABLE_IN_ALL_OF) if (obj[k] != null) fail("keyword '$k' is not supported inside 'allOf'")
            return when (obj["additionalProperties"]) {
                null, Json.Bool(true) -> null
                Json.Bool(false) -> (obj["properties"] as? Json.Obj)?.members?.keys.orEmpty().toSet()
                else -> fail("keyword 'additionalProperties' is not supported inside 'allOf' unless it is a boolean")
            }
        }

        private fun visitObject(schema: Json.Obj, hint: String, depth: Int): String {
            val properties = schema["properties"]?.let(::propertySchemas).orEmpty()
            val required = schema["required"]?.let { requiredNames(it, notAString = "'required' must contain strings") }.orEmpty()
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
            val min = intKeyword(schema, "minItems") ?: 0
            val max = intKeyword(schema, "maxItems")
            if (max != null && max < min) fail("maxItems ($max) < minItems ($min)")
            tupleItems(schema)?.let { tuple ->
                val length = min..(max ?: Int.MAX_VALUE)
                // An empty tuple says nothing about the items that `items` or `minItems` ask for.
                if (tuple.isNotEmpty() || !hasItemsAfterTuple(schema, 0, length)) return visitTuple(schema, tuple, length, hint, depth)
            }
            // llama.cpp counts the optional group around an array that may be empty as one more repeated rule.
            if (min == 0 && max != null && max >= MAX_REPETITION) {
                fail("'maxItems' must be in 0..${MAX_REPETITION - 1} unless 'minItems' is at least 1, was $max")
            }
            if (max == 0) return addRule(hint, """"[" space "]" space""")
            val item = arrayItem(schema, hint, depth)
            val more = "( \",\" space $item )"
            val body = if (min == 0) {
                "\"[\" space ( $item ${more}${repetition(0, max?.minus(1))} )? \"]\" space"
            } else {
                "\"[\" space $item ${more}${repetition(min - 1, max?.minus(1))} \"]\" space"
            }
            return addRule(hint, body)
        }

        /** The items of `prefixItems`: none for `items: false` alone (only the empty array is valid); `null`: no tuple. */
        private fun tupleItems(schema: Json.Obj): List<Json>? = when (val prefix = schema["prefixItems"]) {
            null -> if (schema["items"] == Json.Bool(false)) emptyList() else null
            else -> (prefix as? Json.Arr)?.items ?: fail("'prefixItems' must be an array")
        }

        private fun arrayItem(schema: Json.Obj, hint: String, depth: Int): String = when (val items = schema["items"]) {
            null -> usePrimitive("value")
            else -> visit(items, "$hint-item", depth + 1)
        }

        /**
         * `prefixItems` [tuple]: all its items (the first `maxItems` if fewer), then those `items` / `minItems` ask
         * for, with the array's length in [length].
         */
        private fun visitTuple(schema: Json.Obj, tuple: List<Json>, length: IntRange, hint: String, depth: Int): String {
            val items = tuple.take(length.last).mapIndexed { i, s -> visit(s, "$hint-tuple-$i", depth + 1) }
            val body = StringBuilder(""""[" space """)
            if (items.isNotEmpty()) body.append(items.joinToString(""" "," space """)).append(' ')
            if (hasItemsAfterTuple(schema, tuple.size, length)) {
                val max = length.last.takeIf { it != Int.MAX_VALUE }?.minus(tuple.size)
                val bounds = repetition((length.first - tuple.size).coerceAtLeast(0), max)
                body.append("""( "," space ${arrayItem(schema, hint, depth)} )$bounds """)
            }
            return addRule(hint, body.append(""""]" space""").toString())
        }

        /** Whether an array starting with a tuple of [size] items goes on: `items` describes more, or the [length] needs them. */
        private fun hasItemsAfterTuple(schema: Json.Obj, size: Int, length: IntRange): Boolean {
            val items = schema["items"]
            if (items == Json.Bool(false)) {
                if (length.first > size) fail("minItems (${length.first}) is more than the $size 'prefixItems' that 'items: false' allows")
                return false
            }
            return length.last > size && (items != null || length.first > size)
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

    /** `MAX_REPETITION_THRESHOLD` of llama-grammar.cpp: it drops a larger maximum and refuses a larger minimum. */
    private const val MAX_REPETITION = 2000L
}
