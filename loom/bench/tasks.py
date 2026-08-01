"""Benchmark task suite: 8 families x 2 variants (A, B). Each B variant is a
related-but-distinct task from its A -- built in so the memory-ablation
benchmark has something real to measure (does retrieving A's stored
decision/error actually help solve B faster / in fewer attempts?), rather
than an artificial "recall this string" test.

Every task ships hidden tests (assert-based, matching loom.sandbox's
harness) that the coder never sees -- grading is by actually executing the
generated function, not by an LLM's opinion of its own code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchTask:
    id: str
    family: str
    variant: str  # "A" or "B"
    description: str
    test_code: str


TASKS: list[BenchTask] = [
    BenchTask(
        id="email_validation_a",
        family="email_validation",
        variant="A",
        description=(
            "Write a function `validate_email(s: str) -> bool` that returns True only if s looks like a "
            "plausible email address: exactly one '@', a non-empty local part with no spaces, and a domain "
            "part containing at least one '.' with non-empty labels (no leading/trailing '.' or '@', no spaces)."
        ),
        test_code=(
            "def test_valid():\n"
            "    assert validate_email('a@b.com') is True\n"
            "    assert validate_email('john.doe@example.co.uk') is True\n"
            "def test_invalid():\n"
            "    assert validate_email('not-an-email') is False\n"
            "    assert validate_email('a@@b.com') is False\n"
            "    assert validate_email('a@b') is False\n"
            "    assert validate_email('a b@c.com') is False\n"
            "    assert validate_email('@b.com') is False\n"
            "    assert validate_email('a@.com') is False\n"
        ),
    ),
    BenchTask(
        id="email_extraction_b",
        family="email_validation",
        variant="B",
        description=(
            "Write a function `extract_emails(text: str) -> list[str]` that scans free text and returns every "
            "substring that is a plausible email address (same definition as: exactly one '@', non-empty local "
            "part with no spaces, domain with at least one '.' and non-empty labels), in the order found, no "
            "duplicates removed."
        ),
        test_code=(
            "def test_basic():\n"
            "    out = extract_emails('contact a@b.com or john.doe@example.co.uk today')\n"
            "    assert out == ['a@b.com', 'john.doe@example.co.uk']\n"
            "def test_ignores_junk():\n"
            "    out = extract_emails('no email here, just text and a@ or @b.com fragments')\n"
            "    assert out == []\n"
            "def test_mixed():\n"
            "    out = extract_emails('first: x@y.io, second is broken@nodot, third: z@w.dev.')\n"
            "    assert 'x@y.io' in out and 'z@w.dev' in out and 'broken@nodot' not in out\n"
        ),
    ),
    BenchTask(
        id="palindrome_check_a",
        family="palindrome",
        variant="A",
        description=(
            "Write a function `is_palindrome(s: str) -> bool` that returns True if s is a palindrome when "
            "ignoring case and any character that is not a letter or digit."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert is_palindrome('racecar') is True\n"
            "    assert is_palindrome('A man, a plan, a canal: Panama') is True\n"
            "def test_negative():\n"
            "    assert is_palindrome('hello') is False\n"
            "def test_edge():\n"
            "    assert is_palindrome('') is True\n"
            "    assert is_palindrome('.,!') is True\n"
        ),
    ),
    BenchTask(
        id="longest_palindrome_b",
        family="palindrome",
        variant="B",
        description=(
            "Write a function `longest_palindromic_substring(s: str) -> str` that returns the longest contiguous "
            "substring of s that is a palindrome (case-sensitive, exact characters, no ignoring punctuation). If "
            "there are multiple of the same maximal length, return the first one found scanning left to right."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert longest_palindromic_substring('babad') in ('bab', 'aba')\n"
            "    assert longest_palindromic_substring('cbbd') == 'bb'\n"
            "def test_single_char():\n"
            "    assert longest_palindromic_substring('a') == 'a'\n"
            "def test_whole_string():\n"
            "    assert longest_palindromic_substring('abccba') == 'abccba'\n"
        ),
    ),
    BenchTask(
        id="balanced_brackets_a",
        family="parentheses",
        variant="A",
        description=(
            "Write a function `is_balanced(s: str) -> bool` that returns True if every '(', '[', '{' in s is "
            "matched with the correct corresponding closing bracket in the correct order. Ignore all other "
            "characters."
        ),
        test_code=(
            "def test_balanced():\n"
            "    assert is_balanced('([{}])') is True\n"
            "    assert is_balanced('a(b[c]d)e') is True\n"
            "def test_unbalanced():\n"
            "    assert is_balanced('([)]') is False\n"
            "    assert is_balanced('(((') is False\n"
            "    assert is_balanced('}') is False\n"
        ),
    ),
    BenchTask(
        id="min_add_parens_b",
        family="parentheses",
        variant="B",
        description=(
            "Write a function `min_add_to_make_valid(s: str) -> int` where s contains only '(' and ')' "
            "characters. Return the minimum number of parentheses (of either kind) that must be added to make "
            "s valid (every open has a matching close, in order)."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert min_add_to_make_valid('())') == 1\n"
            "    assert min_add_to_make_valid('(((') == 3\n"
            "def test_already_valid():\n"
            "    assert min_add_to_make_valid('()()') == 0\n"
            "def test_mixed():\n"
            "    assert min_add_to_make_valid(')(') == 2\n"
        ),
    ),
    BenchTask(
        id="csv_line_a",
        family="csv_parsing",
        variant="A",
        description=(
            "Write a function `parse_csv_line(line: str) -> list[str]` that splits one line of CSV into fields "
            "on commas, EXCEPT commas inside double-quoted fields, which are treated as literal text. Quotes "
            "surrounding a field should be stripped from the output. Assume no escaped quotes within a field."
        ),
        test_code=(
            "def test_simple():\n"
            "    assert parse_csv_line('a,b,c') == ['a', 'b', 'c']\n"
            "def test_quoted_comma():\n"
            "    assert parse_csv_line('a,\"b,c\",d') == ['a', 'b,c', 'd']\n"
            "def test_trailing_empty():\n"
            "    assert parse_csv_line('a,,c') == ['a', '', 'c']\n"
        ),
    ),
    BenchTask(
        id="csv_to_dicts_b",
        family="csv_parsing",
        variant="B",
        description=(
            "Write a function `csv_to_dicts(lines: list[str], header: list[str]) -> list[dict]` that parses "
            "each line in `lines` as one CSV row (commas separate fields, double-quoted fields may contain "
            "literal commas, quotes stripped) and returns a list of dicts mapping each `header` column name to "
            "the corresponding field value for that row."
        ),
        test_code=(
            "def test_basic():\n"
            "    rows = csv_to_dicts(['1,Alice,NYC', '2,Bob,LA'], ['id', 'name', 'city'])\n"
            "    assert rows == [\n"
            "        {'id': '1', 'name': 'Alice', 'city': 'NYC'},\n"
            "        {'id': '2', 'name': 'Bob', 'city': 'LA'},\n"
            "    ]\n"
            "def test_quoted_field():\n"
            "    rows = csv_to_dicts(['1,\"Doe, Jane\",Chicago'], ['id', 'name', 'city'])\n"
            "    assert rows == [{'id': '1', 'name': 'Doe, Jane', 'city': 'Chicago'}]\n"
        ),
    ),
    BenchTask(
        id="parse_iso_date_a",
        family="date_parsing",
        variant="A",
        description=(
            "Write a function `parse_iso_date(s: str) -> tuple[int, int, int]` that parses a 'YYYY-MM-DD' "
            "string and returns (year, month, day) as integers. Raise ValueError for malformed input."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert parse_iso_date('2024-03-05') == (2024, 3, 5)\n"
            "def test_invalid():\n"
            "    try:\n"
            "        parse_iso_date('not-a-date')\n"
            "        assert False, 'expected ValueError'\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    ),
    BenchTask(
        id="days_between_b",
        family="date_parsing",
        variant="B",
        description=(
            "Write a function `days_between(d1: str, d2: str) -> int` where d1 and d2 are 'YYYY-MM-DD' strings. "
            "Return the absolute number of calendar days between them (using the standard library's date "
            "handling, e.g. the datetime module, is fine)."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert days_between('2024-01-01', '2024-01-10') == 9\n"
            "def test_order_independent():\n"
            "    assert days_between('2024-03-05', '2024-01-01') == days_between('2024-01-01', '2024-03-05')\n"
            "def test_same_day():\n"
            "    assert days_between('2024-01-01', '2024-01-01') == 0\n"
        ),
    ),
    BenchTask(
        id="caesar_encrypt_a",
        family="caesar_cipher",
        variant="A",
        description=(
            "Write a function `caesar_encrypt(s: str, shift: int) -> str` implementing a Caesar cipher: shift "
            "each letter by `shift` positions in the alphabet (wrapping around), preserving case, and leaving "
            "non-letter characters unchanged."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert caesar_encrypt('abc', 1) == 'bcd'\n"
            "    assert caesar_encrypt('xyz', 3) == 'abc'\n"
            "def test_case_and_symbols():\n"
            "    assert caesar_encrypt('Hello, World!', 5) == 'Mjqqt, Btwqi!'\n"
        ),
    ),
    BenchTask(
        id="caesar_crack_b",
        family="caesar_cipher",
        variant="B",
        description=(
            "Write a function `caesar_crack(ciphertext: str, common_word: str) -> int` that brute-forces all 26 "
            "Caesar shifts (decrypting ciphertext the same way `caesar_encrypt` encrypts, just in reverse) and "
            "returns the shift value (0-25) that was originally used to encrypt, identified because decrypting "
            "with that shift makes `common_word` (case-insensitive) appear in the decrypted text. Assume exactly "
            "one shift works."
        ),
        test_code=(
            "def test_basic():\n"
            "    # 'the secret plan' encrypted with shift 7\n"
            "    cipher = ''.join(\n"
            "        chr((ord(c) - 97 + 7) % 26 + 97) if c.islower() else c\n"
            "        for c in 'the secret plan'\n"
            "    )\n"
            "    assert caesar_crack(cipher, 'secret') == 7\n"
        ),
    ),
    BenchTask(
        id="word_frequency_a",
        family="word_frequency",
        variant="A",
        description=(
            "Write a function `word_frequency(text: str) -> dict[str, int]` that lowercases text, splits it "
            "into words on any run of non-alphabetic characters, and returns a dict mapping each nonempty word "
            "to its occurrence count."
        ),
        test_code=(
            "def test_basic():\n"
            "    out = word_frequency('The cat sat. The cat ran!')\n"
            "    assert out == {'the': 2, 'cat': 2, 'sat': 1, 'ran': 1}\n"
        ),
    ),
    BenchTask(
        id="top_k_words_b",
        family="word_frequency",
        variant="B",
        description=(
            "Write a function `top_k_words(text: str, k: int) -> list[str]` that computes word frequency the "
            "same way (lowercase, split on non-alphabetic runs) and returns the `k` most frequent words, most "
            "frequent first; ties broken alphabetically."
        ),
        test_code=(
            "def test_basic():\n"
            "    text = 'the cat sat the cat ran the dog barked'\n"
            "    assert top_k_words(text, 2) == ['the', 'cat']\n"
            "def test_tie_break():\n"
            "    assert top_k_words('b a b a c', 2) == ['a', 'b']\n"
        ),
    ),
    BenchTask(
        id="transpose_a",
        family="matrix",
        variant="A",
        description=(
            "Write a function `transpose(matrix: list[list[float]]) -> list[list[float]]` that returns the "
            "transpose of a rectangular 2D list."
        ),
        test_code=(
            "def test_basic():\n"
            "    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n"
            "def test_square():\n"
            "    assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]\n"
        ),
    ),
    BenchTask(
        id="matrix_multiply_b",
        family="matrix",
        variant="B",
        description=(
            "Write a function `matrix_multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]` "
            "that returns the standard matrix product of a (m x n) and b (n x p), an (m x p) result. You may find "
            "it useful to transpose b first to make the row-by-row dot products straightforward."
        ),
        test_code=(
            "def test_basic():\n"
            "    a = [[1, 2], [3, 4]]\n"
            "    b = [[5, 6], [7, 8]]\n"
            "    assert matrix_multiply(a, b) == [[19, 22], [43, 50]]\n"
            "def test_non_square():\n"
            "    a = [[1, 2, 3]]\n"
            "    b = [[1], [1], [1]]\n"
            "    assert matrix_multiply(a, b) == [[6]]\n"
        ),
    ),
]

FAMILIES = sorted({t.family for t in TASKS})
