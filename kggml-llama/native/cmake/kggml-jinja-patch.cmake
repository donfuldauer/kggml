# Kggml patch of the pinned llama.cpp Jinja engine (common/jinja/runtime.cpp and value.cpp), applied to copies in the
# build tree; the submodule itself is never modified (same approach as kggml-whisper/native/cmake/kggml-whisper-patch.cmake).
#
# #335: chat templates come with downloaded GGUFs and are untrusted. The engine bounds recursion but not loop work or
# the size of the values a template builds, so a template could hold the engine thread for hours or exhaust memory.
# The patched copies charge the execution budget of src/jinja_budget.hpp (installed by src/chat_template.cpp around
# every template init and render; without it every charge is free):
#   runtime.cpp  statement::execute charges one step per executed AST node and the value every node makes (not
#                lookups: identifiers and attribute / index expressions, or a function that returns an array it was
#                given, like append(), which would make a list built entry by entry quadratic; array / object literals
#                also the strings they hold); concatenation charges what it appends (`s ~ t`: t's bytes, `l + m`: m's entries and
#                strings); blocks and loops charge the strings they emit; `str * n` charges n steps and its bytes
#                before building them.
#   value.cpp    range() charges its length (steps and items) before building the list and builds exactly that many
#                elements (upstream's increment could overflow near the int64 limits and keep going); replace()
#                charges each replacement (an empty needle: all of them up front) and builds its result in linear time
#                (upstream replaced in place, quadratic in the number of hits; the result is identical: non-overlapping,
#                left to right);
#                indent(width) charges the width before allocating it and the indentation before indenting;
#                append() charges the value it keeps; join() charges the separators and each element's text, and
#                tojson(indent=...) its
#                indentation before building the string.
#
# Each pattern must match exactly once: if a llama.cpp bump changes this code, configuring fails here instead of
# silently shipping an unmetered engine.
#
# Use from CMake:   kggml_patch_jinja(<llama.cpp common/jinja dir> <output dir>)
#                   (writes <output dir>/runtime.cpp and <output dir>/value.cpp)
# Or as a script:   cmake -DKGGML_JINJA_SRC_DIR=<dir> -DKGGML_JINJA_OUT_DIR=<dir> -P kggml-jinja-patch.cmake

# Writes `content` to `path` only when it changed, so reconfiguring does not force a rebuild.
function(_kggml_jinja_write_if_changed path content)
    set(_existing "")
    if(EXISTS "${path}")
        file(READ "${path}" _existing)
    endif()
    if(NOT _existing STREQUAL content)
        file(WRITE "${path}" "${content}")
    endif()
endfunction()

# Replaces the single occurrence of `needle` in the variable named `var`; fails unless there is exactly one.
function(_kggml_jinja_replace_once var file needle replacement)
    set(_text "${${var}}")
    string(LENGTH "${_text}" _before)
    string(REPLACE "${needle}" "" _without "${_text}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 1)
        string(REGEX REPLACE "\n.*" "" _first_line "${needle}")
        message(
            FATAL_ERROR
            "kggml Jinja patch (#335): common/jinja/${file} has ${_count} occurrences of '${_first_line}', expected "
            "1; llama.cpp changed, update kggml-llama/native/cmake/kggml-jinja-patch.cmake"
        )
    endif()
    string(REPLACE "${needle}" "${replacement}" _text "${_text}")
    set(${var} "${_text}" PARENT_SCOPE)
endfunction()

# The copies live outside common/jinja/, so their quoted includes of the engine's own headers name the directory
# ("value.h" -> "jinja/value.h", resolved through common/). Adding common/jinja/ to the include path instead would
# let its string.h shadow the C library's <string.h>.
function(_kggml_jinja_local_includes var)
    string(
        REGEX REPLACE "#include \"(caps|lexer|parser|runtime|string|utils|value)\\.h\""
        "#include \"jinja/\\1.h\""
        _text
        "${${var}}"
    )
    set(${var} "${_text}" PARENT_SCOPE)
endfunction()

function(kggml_patch_jinja src_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")
    set(_header
        "// kggml #335: patched copy (kggml-llama/native/cmake/kggml-jinja-patch.cmake)
#include \"jinja_budget.hpp\"
"
    )
    set(_b "kggml::llama::jinja_budget")

    # --- runtime.cpp -------------------------------------------------------------------------------------------------
    file(READ "${src_dir}/runtime.cpp" _runtime)
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "value statement::execute(context & ctx) const {
    std::exception_ptr pending;
    std::string message;
    try {
        return execute_impl(ctx);"
        "value statement::execute(context & ctx) const {
    ${_b}::charge_step();
    std::exception_ptr pending;
    std::string message;
    try {
        value kggml_result = execute_impl(ctx);
        if (dynamic_cast<const identifier *>(this) != nullptr || dynamic_cast<const member_expression *>(this) != nullptr ||
            dynamic_cast<const binary_expression *>(this) != nullptr) {
            // lookups return values that already exist; binary expressions charge what they build themselves
        } else if (is_val<value_array>(kggml_result) && kggml_result.use_count() > 1) {
            // an array something else holds already exists too: append() returns the array it added to
        } else if (dynamic_cast<const array_literal *>(this) != nullptr || dynamic_cast<const tuple_literal *>(this) != nullptr ||
                   dynamic_cast<const object_literal *>(this) != nullptr) {
            ${_b}::charge_container(kggml_result);
        } else {
            ${_b}::charge_value(kggml_result);
        }
        return kggml_result;"
    )
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "        if (repeat <= 0) {
            return res;
        }
        for (int64_t i = 0; i < repeat; ++i) {"
        "        if (repeat <= 0) {
            return res;
        }
        ${_b}::charge_repeat(str, static_cast<uint64_t>(repeat));
        for (int64_t i = 0; i < repeat; ++i) {"
    )
    # concatenation: what it appends (charging the whole result would make templates that accumulate quadratic);
    # the copied left operand is copy work, which only samples the deadline
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "        auto output = left_val->as_string().append(right_val->as_string());"
        "        const auto kggml_right = right_val->as_string();
        ${_b}::charge_string(kggml_right);
        auto output = left_val->as_string();
        ${_b}::charge_copy(output);
        output.append(kggml_right);"
    )
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "            auto & left_arr = left_val->as_array();
            auto & right_arr = right_val->as_array();"
        "            ${_b}::charge_container(right_val);
            auto & left_arr = left_val->as_array();
            auto & right_arr = right_val->as_array();
            ${_b}::charge_copy_items(static_cast<uint64_t>(left_arr.size()) + static_cast<uint64_t>(right_arr.size()));"
    )
    # output emitted by blocks and loops
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "        result->push_back(stmt->execute(ctx));"
        "        value kggml_val = stmt->execute(ctx);
        ${_b}::charge_kept(kggml_val);
        result->push_back(std::move(kggml_val));"
    )
    _kggml_jinja_replace_once(_runtime runtime.cpp
        "                value val = stmt->execute(loop_scope);
                result->push_back(val);"
        "                value val = stmt->execute(loop_scope);
                ${_b}::charge_kept(val);
                result->push_back(val);"
    )
    _kggml_jinja_local_includes(_runtime)
    _kggml_jinja_write_if_changed("${out_dir}/runtime.cpp" "${_header}${_runtime}")

    # --- value.cpp ---------------------------------------------------------------------------------------------------
    file(READ "${src_dir}/value.cpp" _value)
    # range(): the list length, charged before the list is built, which then has exactly that many elements, each
    # computed from its index (upstream's `i += step` could overflow past the last element near the int64 limits).
    _kggml_jinja_replace_once(_value value.cpp
        "            if (step > 0) {
                for (int64_t i = start; i < stop; i += step) {
                    out->push_back(mk_val<value_int>(i));
                }
            } else {
                for (int64_t i = start; i > stop; i += step) {
                    out->push_back(mk_val<value_int>(i));
                }
            }"
        "            uint64_t kggml_count = 0;
            if (step > 0 && start < stop) {
                kggml_count = (static_cast<uint64_t>(stop) - static_cast<uint64_t>(start) - 1) / static_cast<uint64_t>(step) + 1;
            } else if (step < 0 && start > stop) {
                kggml_count = (static_cast<uint64_t>(start) - static_cast<uint64_t>(stop) - 1) / (0 - static_cast<uint64_t>(step)) + 1;
            }
            ${_b}::charge_steps(kggml_count);
            ${_b}::charge_items(kggml_count);
            for (uint64_t kggml_k = 0; kggml_k < kggml_count; ++kggml_k) {
                // modulo 2^64: start + k * step, which lies between start and the last element
                out->push_back(mk_val<value_int>(static_cast<int64_t>(static_cast<uint64_t>(start) + kggml_k * static_cast<uint64_t>(step))));
            }"
    )
    # replace(): an empty needle inserts at every position, charged up front; otherwise each match is charged before it
    # is appended. The result is built in linear time.
    _kggml_jinja_replace_once(_value value.cpp
        "            if (old_str != new_str) {
                size_t pos = 0;
                if (old_str.empty()) {"
        "            if (old_str != new_str && old_str.empty()) {
                ${_b}::charge_bytes(${_b}::mul_sat(str.length() + 1, new_str.length()));
            }
            if (old_str != new_str) {
                size_t pos = 0;
                if (old_str.empty()) {"
    )
    _kggml_jinja_replace_once(_value value.cpp
        "                    while ((pos = str.find(old_str, pos)) != std::string::npos) {
                        str.replace(pos, old_str.length(), new_str);
                        pos += new_str.length();
                    }"
        "                    std::string kggml_out;
                    size_t kggml_from = 0;
                    while ((pos = str.find(old_str, kggml_from)) != std::string::npos) {
                        kggml_out.append(str, kggml_from, pos - kggml_from);
                        ${_b}::charge_bytes(new_str.length());
                        kggml_out += new_str;
                        kggml_from = pos + old_str.length();
                    }
                    kggml_out.append(str, kggml_from, std::string::npos);
                    str = std::move(kggml_out);"
    )
    # indent(): the width before it is allocated, the indentation before the lines are indented.
    _kggml_jinja_replace_once(_value value.cpp
        "            if (is_val<value_int>(val_width)) {
                indent.assign(val_width->as_int(), ' ');"
        "            if (is_val<value_int>(val_width)) {
                ${_b}::charge_bytes(static_cast<uint64_t>(std::max<int64_t>(val_width->as_int(), 0)));
                indent.assign(val_width->as_int(), ' ');"
    )
    _kggml_jinja_replace_once(_value value.cpp
        "            std::string input = val_input->as_string().str();
            std::istringstream iss = std::istringstream(input);"
        "            std::string input = val_input->as_string().str();
            ${_b}::charge_bytes(${_b}::mul_sat(indent.size(), static_cast<uint64_t>(std::count(input.begin(), input.end(), '\\n')) + 1));
            std::istringstream iss = std::istringstream(input);"
    )
    # append(): the kept value.
    _kggml_jinja_replace_once(_value value.cpp
        "            arr_editable->push_back(args.get_pos(1));"
        "            ${_b}::charge_items(1);
            ${_b}::charge_kept(args.get_pos(1));
            arr_editable->push_back(args.get_pos(1));"
    )
    # join(): the separators.
    _kggml_jinja_replace_once(_value value.cpp
        "            const std::string delim = val_delim->is_undefined() ? \"\" : val_delim->as_string().str();
            std::string result;"
        "            const std::string delim = val_delim->is_undefined() ? \"\" : val_delim->as_string().str();
            ${_b}::charge_bytes(${_b}::mul_sat(delim.size(), arr.size()));
            std::string result;"
    )
    # join(): each element's text before it is appended (many entries can share one large string).
    _kggml_jinja_replace_once(_value value.cpp
        "                result += val_arr->as_string().str();"
        "                const std::string kggml_item = val_arr->as_string().str();
                ${_b}::charge_bytes(kggml_item.size());
                result += kggml_item;"
    )
    # tojson(): the indentation and separators.
    _kggml_jinja_replace_once(_value value.cpp
        "    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, sort_keys);"
        "    ${_b}::charge_json(args.get_pos(0), indent, item_sep.size(), key_sep.size());
    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, sort_keys);"
    )
    _kggml_jinja_local_includes(_value)
    _kggml_jinja_write_if_changed("${out_dir}/value.cpp" "${_header}${_value}")
endfunction()

# common/chat-tts-norm.cpp (#414): the pattern, replacement and dictionary functions of a speech model's "tts" template.
# The engine charges what a function returns only once it has been built, so these copies charge before they allocate:
#   replacements  every replaced piece, and the parsed replacement itself;
#   scans         the decoded text, every match with its groups, and the text of every segment;
#   dictionaries  the values a dictionary entry's JSON becomes;
#   matching      never limited (a rule may look at every character), but it samples the deadline: a pattern that
#                 looks ahead at every character takes quadratic time;
#   patterns      at most 64 nested groups (parser and matcher recurse) and 64 KiB of rules in one scan.
function(kggml_patch_tts_norm common_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")
    set(_header
        "// kggml #414: patched copy (kggml-llama/native/cmake/kggml-jinja-patch.cmake)
#include \"jinja_budget.hpp\"
"
    )
    set(_b "kggml::llama::jinja_budget")
    set(_f "../chat-tts-norm.cpp")
    file(READ "${common_dir}/chat-tts-norm.cpp" _norm)
    # patterns
    _kggml_jinja_replace_once(_norm "${_f}"
        "    tts_norm_pattern_node parse_group() {"
        "    int kggml_depth = 0;
    tts_norm_pattern_node parse_group() {
        if (kggml_depth >= 64) {
            fail(\"groups are nested too deeply\");
        }
        kggml_depth++;
        tts_norm_pattern_node kggml_node = kggml_parse_group();
        kggml_depth--;
        return kggml_node;
    }

    tts_norm_pattern_node kggml_parse_group() {"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "static std::vector<std::pair<std::string, std::string>> tts_norm_rules_from_value(const value & v) {
    std::vector<std::pair<std::string, std::string>> rules;"
        "struct kggml_tts_norm_rules : std::vector<std::pair<std::string, std::string>> {
    size_t total = 0;
    void emplace_back(const std::string & name, const std::string & pattern) {
        total += name.size() + pattern.size() + 64;
        if (total > 64 * 1024) {
            throw std::runtime_error(\"tts_norm_scan: too many or too long rules\");
        }
        push_back({name, pattern});
    }
};

static std::vector<std::pair<std::string, std::string>> tts_norm_rules_from_value(const value & v) {
    kggml_tts_norm_rules rules;"
    )
    # matching
    _kggml_jinja_replace_once(_norm "${_f}"
        "        for (const auto & seq : alts) {
            auto saved = caps;"
        "        for (const auto & seq : alts) {
            ${_b}::charge_work(64 + 16 * caps.size());
            auto saved = caps;"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "    bool match_once(const tts_norm_pattern_node & node, size_t i, size_t & end) {"
        "    bool match_once(const tts_norm_pattern_node & node, size_t i, size_t & end) {
        ${_b}::charge_work(64);"
    )
    # scans
    _kggml_jinja_replace_once(_norm "${_f}"
        "    tts_norm_decode_utf8(text, cpts, offs);"
        "    ${_b}::charge_bytes(${_b}::mul_sat(text.size(), sizeof(uint32_t) + sizeof(size_t)));
    tts_norm_decode_utf8(text, cpts, offs);"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "                if (pending < i) {"
        "                ${_b}::charge_items(groups.size() + 2);
                if (pending < i) {"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "        return mk_val<value_string>(string(text.substr(start, end - start), is_input));"
        "        ${_b}::charge_bytes(end - start + sizeof(value_string_t));
        return mk_val<value_string>(string(text.substr(start, end - start), is_input));"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "        auto obj = mk_val<value_object>();
        obj->insert(\"rule\","
        "        ${_b}::charge_bytes(seg.rule < 0 ? 0 : rule_srcs[seg.rule].first.size());
        auto obj = mk_val<value_object>();
        obj->insert(\"rule\","
    )
    # replacements
    _kggml_jinja_replace_once(_norm "${_f}"
        "    std::vector<tts_norm_repl_piece> pieces;"
        "    ${_b}::charge_bytes(${_b}::mul_sat(repl.size(), sizeof(tts_norm_repl_piece)));
    std::vector<tts_norm_repl_piece> pieces;"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "        for (const auto & piece : pieces) {"
        "        ${_b}::charge_work(${_b}::mul_sat(pieces.size(), 16));
        for (const auto & piece : pieces) {"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "                out += piece.literal;"
        "                ${_b}::charge_bytes(piece.literal.size());
                out += piece.literal;"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "            } else if (piece.group == 0) {"
        "            } else if (piece.group == 0) {
                ${_b}::charge_bytes(seg.end - seg.start);"
    )
    _kggml_jinja_replace_once(_norm "${_f}"
        "                    out.append(text, g.first, g.second - g.first);"
        "                    ${_b}::charge_bytes(g.second - g.first);
                    out.append(text, g.first, g.second - g.first);"
    )
    # dictionaries: two characters of JSON become a value of some tens of bytes
    _kggml_jinja_replace_once(_norm "${_f}"
        "        return value_from_json(common_json::parse(doc), false);"
        "        ${_b}::charge_bytes(${_b}::mul_sat(doc.size(), 32));
        return value_from_json(common_json::parse(doc), false);"
    )
    _kggml_jinja_write_if_changed("${out_dir}/chat-tts-norm.cpp" "${_header}${_norm}")
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_JINJA_SRC_DIR OR NOT DEFINED KGGML_JINJA_OUT_DIR)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_JINJA_SRC_DIR=<dir> -DKGGML_JINJA_OUT_DIR=<out dir> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_jinja("${KGGML_JINJA_SRC_DIR}" "${KGGML_JINJA_OUT_DIR}")
endif()
