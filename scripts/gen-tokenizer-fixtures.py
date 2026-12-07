#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Write the tokenizer reference fixtures of Qwen/Qwen3-1.7B.

The ids and the pieces come from the `tokenizers` package reading the
`tokenizer.json` of one pinned revision. The tokenizer files are downloaded
once, outside the repository, and refused when their SHA-256 differs.

    python3 -m venv ~/.cache/rabbit/venv-tokenizers
    ~/.cache/rabbit/venv-tokenizers/bin/pip install --no-deps tokenizers==0.23.3
    ~/.cache/rabbit/venv-tokenizers/bin/python -I scripts/gen-tokenizer-fixtures.py

With `--rust-tables` it prints the `\\p{L}` and `\\p{N}` tables of
`rabbit-infer/src/bpe.rs` instead.
"""

import hashlib
import json
import pathlib
import sys
import urllib.request

import tokenizers
from tokenizers import Regex, Tokenizer, decoders, normalizers

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
DIRECTORY = pathlib.Path.home() / ".cache" / "rabbit" / "qwen3-tokenizer"
FIXTURE = (
    pathlib.Path(__file__).resolve().parent.parent
    / "rabbit-infer"
    / "tests"
    / "fixtures"
    / "qwen3_tokenizer.json"
)

CASES = [
    ("empty", ""),
    ("plain", "The capital of France is"),
    ("punctuation", "Hello, world! (Really?) -- yes... \"quoted\" [x] {y} <z> a/b\\c @#$%^&*"),
    ("code_rust", "fn main() {\n    let x: u32 = 0x1F;\n\tif x >= 31 { println!(\"{x}\"); }\n}\n"),
    ("code_python", "def f(a_b, *args):\n    return [i**2 for i in range(10)]  # done\n\n\nf(__name__)"),
    ("json", '{"name": "list_files", "arguments": {"path": "/tmp", "depth": 3, "all": true, "x": null}}'),
    ("digits", "0 7 42 1234567890 3.14159 -2e10 1,000,000 v2.5.1 x86_64"),
    ("other_numbers", "٣٤٥ ४५ ½ ² ①② １２３"),
    ("contractions", "I'm sure we're here; they've said you'll see he'd go, it's fine, don't."),
    ("contractions_case", "I'M SURE WE'RE HERE, THEY'VE, YOU'LL, HE'D, IT'S, DON'T, we'Re, 'Ll"),
    ("contractions_edge", "'tis rock'n'roll 'quoted' ''s it’s x'ſ a'ss ' s '"),
    ("spaces", "  double  spaces   and trailing   "),
    ("only_spaces", "     "),
    ("newlines", "a\nb\n\nc\r\nd \n e\n   \n\n   f.\n\ng:  \n"),
    ("tabs_and_controls", "\ta\t\tb \t\n\tc\x0bd\x0ce\x1cf\x00g"),
    ("unicode_spaces", "a b  c　d e\u0085f 1 g​h"),
    ("space_before_symbols", "x  !! y \t?? 1  2  ! _a __b"),
    ("latin", "Café naïve façade Über straße Łódź mañana São Paulo"),
    ("greek_cyrillic", "Καλημέρα κόσμε. Привет, мир!"),
    ("cjk", "你好，世界。日本語のテキスト 안녕하세요 123年"),
    ("arabic_hebrew", "مَرْحَبًا بالعالم שָׁלוֹם"),
    ("indic_thai", "नमस्ते दुनिया தமிழ் สวัสดีครับ"),
    ("combining_marks", "q̃ x́y ́a a‍́ कि! .ाa"),
    ("letter_numbers", "Ⅻ Ⅳth xⅠy 〇一 ᛮᛯ aⅠ"),
    ("letter_symbols", "ⒶⒷ aⓐb \U0001f130\U0001f131"),
    # Assigned after the Unicode version of the reference, which reads them as symbols.
    ("newer_unicode", "a࢏b x꟎ \U000323b0\U000323b1 y\U00011de0\U00011de1"),
    ("emoji", "ok \U0001f600\U0001f468‍\U0001f469‍\U0001f467 \U0001f1ea\U0001f1f8 ❤️!"),
    (
        "chat",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "chat_tools",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"
        '{"name": "f", "arguments": {}}\n</tool_call><|im_end|><|endoftext|>',
    ),
]


def fetch():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = DIRECTORY / name
        if not path.is_file():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url) as response:
                path.write_bytes(response.read())
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{path}: sha256 {actual}, expected {expected}")


def class_ranges(pattern):
    """The ranges of the code points the regex engine of `tokenizers` matches."""
    every = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000)
    kept = set(normalizers.Replace(Regex(pattern), "").normalize_str(every))
    ranges = []
    for code in (ord(c) for c in every if c not in kept):
        if ranges and code == ranges[-1][1] + 1:
            ranges[-1][1] = code
        else:
            ranges.append([code, code])
    return ranges


def class_sha256(pattern):
    text = "".join(f"{first:x} {last:x}\n" for first, last in class_ranges(pattern))
    return hashlib.sha256(text.encode()).hexdigest()


def print_rust_tables():
    for name, letter in (("LETTERS", "L"), ("NUMBERS", "N")):
        ranges = class_ranges(rf"\p{{{letter}}}")
        print(f"/// `\\p{{{letter}}}` of the reference tokenizer, as ranges of code points.")
        print("#[rustfmt::skip]")
        print(f"const {name}: [(u32, u32); {len(ranges)}] = [")
        for start in range(0, len(ranges), 5):
            row = " ".join(f"({a:#x}, {b:#x})," for a, b in ranges[start : start + 5])
            print(f"    {row}")
        print("];")


def main():
    if sys.argv[1:] == ["--rust-tables"]:
        print_rust_tables()
        return
    fetch()
    path = DIRECTORY / "tokenizer.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(path))
    added = [token["content"] for token in document["added_tokens"]]
    byte_level = decoders.ByteLevel()

    cases = []
    for name, text in CASES:
        case = {"name": name, "text": text}
        case["added_tokens"] = any(token in text for token in added)
        if not case["added_tokens"]:
            # The fixtures hold only text the NFC normalizer leaves alone.
            if tokenizer.normalizer.normalize_str(text) != text:
                raise SystemExit(f"{name}: the text is not in NFC")
            pieces = [
                byte_level.decode([piece])
                for piece, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text)
            ]
            if "".join(pieces) != text:
                raise SystemExit(f"{name}: the pieces do not cover the text")
            case["pieces"] = pieces
        case["ids"] = tokenizer.encode(text, add_special_tokens=False).ids
        cases.append(case)

    header = {
        "model": MODEL,
        "revision": REVISION,
        "tokenizer_json_sha256": FILES["tokenizer.json"],
        "tokenizers": tokenizers.__version__,
        "pattern": document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
        "letter_sha256": class_sha256(r"\p{L}"),
        "number_sha256": class_sha256(r"\p{N}"),
        "space_sha256": class_sha256(r"\s"),
    }
    lines = [f"  {json.dumps(key)}: {json.dumps(value)}," for key, value in header.items()]
    body = ",\n".join(f"    {json.dumps(case)}" for case in cases)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        "{\n" + "\n".join(lines) + '\n  "cases": [\n' + body + "\n  ]\n}\n",
        encoding="ascii",
    )
    print(f"{FIXTURE.name}: {len(cases)} cases")


if __name__ == "__main__":
    main()
