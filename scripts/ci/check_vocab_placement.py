#!/usr/bin/env python3
"""Checks where stable-diffusion.cpp's tokenizer vocabularies ended up in the built libraries (issue #450).

libkggml_diffusion must embed the CLIP merges and none of the T5, UMT5, Qwen2 or Mistral vocabularies, which live in
the tokenizer add-ons' data libraries (libkggml_diffusion_vocab_<name>). For each vocabulary array of the pinned
upstream headers (src/tokenizers/vocab/*.hpp, `static const unsigned char <name>[] = { 0x.., ... };`) this takes a
256-byte slice from the middle of the data (distinctive, unlike the generic start of a JSON file) and looks for it in
the libraries' bytes, which works on stripped ELF / Mach-O libraries and static archives alike.

Usage: check_vocab_placement.py <sd-src-dir> <engine-library> [<vocab-name>=<add-on library> ...]
  <sd-src-dir>      stable-diffusion.cpp's src/ directory
  <vocab-name>      t5 | umt5 | qwen | mistral: that add-on's library must hold its vocabulary
"""

import re
import sys
from pathlib import Path

SLICE = 256
# The upstream arrays (generated header -> array names) and the add-on that provides each one.
ARRAYS = {
    "clip": ("clip_t5.hpp", ["clip_merges_utf8_c_str"]),
    "t5": ("clip_t5.hpp", ["t5_tokenizer_json_str"]),
    "umt5": ("umt5.hpp", ["umt5_tokenizer_json_str"]),
    "qwen": ("qwen.hpp", ["qwen2_merges_utf8_c_str"]),
    "mistral": ("mistral.hpp", ["mistral_merges_utf8_c_str", "mistral_vocab_json_utf8_c_str"]),
}
RE_START = re.compile(r"^static const unsigned char (\w+)\[\] = \{")
RE_BYTE = re.compile(r"0x([0-9a-fA-F]{2})")


def middle_slices(header: Path) -> dict[str, bytes]:
    """{array name: SLICE bytes from the middle of the array} for every array of a generated header."""
    lines = header.read_text(encoding="ascii").splitlines()
    starts = [(i, m.group(1)) for i, line in enumerate(lines) if (m := RE_START.match(line))]
    result = {}
    for first, name in starts:
        last = next(j for j in range(first + 1, len(lines)) if lines[j].startswith("};"))
        middle = (first + 1 + last) // 2
        data = bytearray()
        for line in lines[middle:last]:
            data.extend(int(h, 16) for h in RE_BYTE.findall(line))
            if len(data) >= SLICE:
                break
        if len(data) < SLICE:
            raise SystemExit(f"{header}: array {name} is too short to sample")
        result[name] = bytes(data[:SLICE])
    return result


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    src = Path(argv[0]) / "tokenizers" / "vocab"
    engine = Path(argv[1])
    addons = {}
    for arg in argv[2:]:
        name, _, path = arg.partition("=")
        if name not in ARRAYS or name == "clip" or not path:
            print(f"bad argument {arg!r} (expected t5|umt5|qwen|mistral=<library>)", file=sys.stderr)
            return 2
        addons[name] = Path(path)
    cache: dict[str, dict[str, bytes]] = {}
    engine_bytes = engine.read_bytes()
    errors = []
    for vocab, (header, names) in ARRAYS.items():
        slices = cache.setdefault(header, middle_slices(src / header))
        for array in names:
            in_engine = slices[array] in engine_bytes
            if vocab == "clip" and not in_engine:
                errors.append(f"{engine.name} does not embed the CLIP merges ({array})")
            elif vocab != "clip" and in_engine:
                errors.append(f"{engine.name} embeds the {vocab} vocabulary ({array}); it belongs in its add-on")
            if vocab in addons and slices[array] not in addons[vocab].read_bytes():
                errors.append(f"{addons[vocab].name} does not hold the {vocab} vocabulary ({array})")
    for message in errors:
        print(f"FAIL: {message}", file=sys.stderr)
    if not errors:
        held = ", ".join(f"{name} in {path.name}" for name, path in addons.items())
        print(f"vocabulary placement: OK ({engine.name}: CLIP only{'; ' + held if held else ''})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
