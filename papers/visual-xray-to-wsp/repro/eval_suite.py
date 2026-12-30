"""Deterministic 12-prompt held-out evaluation suite for Visual-X-Ray -> WSP study.

4 categories x 3 prompts = 12 prompts. Every prompt has an exact, mathematically
verified ground-truth answer graded purely deterministically (zero LLM judges).
"""

import math
import re
from dataclasses import dataclass
from typing import Callable, List


@dataclass(frozen=True)
class EvalPrompt:
    id: str
    category: str
    xray_diag: bool
    prompt: str
    expected_desc: str
    check: Callable[[str], bool]


def _extract_explicit_final_payload(text: str) -> str | None:
    """Strict single-terminal anchored FINAL: extractor (fail-closed).

    Enforces:
      1. Line-start anchored `^\\s*FINAL\\s*:` (rejects substrings like `NOTFINAL:`).
      2. Exactly ONE `FINAL:` line in the entire response (rejects multiple/contradictory
         `FINAL:` lines such as wrong `FINAL:` followed by right `FINAL:`).
      3. The single `FINAL:` line MUST be the final (last) non-empty line (rejects trailing
         contradictory text after `FINAL:`).
    """
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    matches: list[tuple[int, str]] = []
    for idx, ln in enumerate(lines):
        m = re.match(r"^\s*FINAL\s*:\s*(.*)$", ln, re.IGNORECASE)
        if m:
            matches.append((idx, m.group(1).strip()))
    if len(matches) != 1:
        return None
    match_idx, payload = matches[0]
    if match_idx != len(lines) - 1:
        return None
    return payload


def _strip_formatting(s: str) -> str:
    """Strip surrounding whitespace, markdown code/bold delimiters, and trailing period."""
    cleaned = s.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("`", "*", "_"):
        cleaned = cleaned[1:-1].strip()
    return cleaned.rstrip(".").strip()


def _check_regex_final(pattern: str) -> Callable[[str], bool]:
    """Fail-closed oracle: requires explicit FINAL: line and grades ONLY its payload."""
    pat = re.compile(pattern, re.IGNORECASE)

    def _fn(answer: str) -> bool:
        if not answer.strip():
            return False
        payload = _extract_explicit_final_payload(answer)
        if payload is None:
            return False
        cleaned = _strip_formatting(payload)
        return bool(pat.fullmatch(cleaned))

    return _fn


def _check_exact_int_final(expected: int) -> Callable[[str], bool]:
    """Fail-closed oracle: requires explicit FINAL: line containing solely the exact integer."""
    target = str(expected)

    def _fn(answer: str) -> bool:
        if not answer.strip():
            return False
        payload = _extract_explicit_final_payload(answer)
        if payload is None:
            return False
        cleaned = _strip_formatting(payload)
        cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        return bool(re.fullmatch(r"-?\d+", cleaned)) and cleaned == target

    return _fn


SYSTEM_PROMPT = (
    "Answer accurately and concisely. Always end with the exact requested FINAL: line."
)


PROMPTS: List[EvalPrompt] = [
    # ------------------------------------------------------------------
    # Category A: Multi-step reasoning & logic (3 prompts)
    # ------------------------------------------------------------------
    EvalPrompt(
        id="logic_01_knights",
        category="reasoning_logic",
        xray_diag=True,
        prompt=(
            "Three engineers — Alice, Bob, and Carol — are each either a Truth-Teller (T) "
            "who always tells the truth, or a Liar (L) who always lies.\n"
            "- Alice says: 'Bob is a Liar.'\n"
            "- Bob says: 'Carol is a Liar.'\n"
            "- Carol says: 'Alice and Bob are both Liars.'\n"
            "Determine each person's type. End with a final line of the exact form:\n"
            "FINAL: Alice=<T|L>, Bob=<T|L>, Carol=<T|L>"
        ),
        expected_desc="Alice=L, Bob=T, Carol=L",
        check=_check_regex_final(
            r"Alice\s*=\s*L\b.*Bob\s*=\s*T\b.*Carol\s*=\s*L\b"
        ),
    ),
    EvalPrompt(
        id="logic_02_schedule",
        category="reasoning_logic",
        xray_diag=False,
        prompt=(
            "Five jobs P, Q, R, S, T run sequentially in time slots 1 through 5 (one job per slot):\n"
            "1. P runs in slot 1.\n"
            "2. S runs in slot 5.\n"
            "3. T runs immediately before Q (slot(Q) = slot(T) + 1).\n"
            "4. R runs strictly after Q and strictly before S.\n"
            "List the exact order of jobs from slot 1 to slot 5. End with:\n"
            "FINAL: <J1>, <J2>, <J3>, <J4>, <J5>"
        ),
        expected_desc="P, T, Q, R, S",
        check=_check_regex_final(r"\bP\s*,\s*T\s*,\s*Q\s*,\s*R\s*,\s*S\b"),
    ),
    EvalPrompt(
        id="logic_03_pin",
        category="reasoning_logic",
        xray_diag=False,
        prompt=(
            "Find the unique 3-digit PIN (digits a, b, c from 0 to 9) satisfying:\n"
            "1. a + b + c = 15\n"
            "2. a = 2 * c\n"
            "3. b = c + 3\n"
            "End your response with:\n"
            "FINAL: <3-digit PIN>"
        ),
        expected_desc="663",
        check=_check_exact_int_final(663),
    ),
    # ------------------------------------------------------------------
    # Category B: Rust / Zig / Python bug diagnosis (3 prompts)
    # ------------------------------------------------------------------
    EvalPrompt(
        id="code_01_rust_underflow",
        category="code_bug_diagnosis",
        xray_diag=True,
        prompt=(
            "Consider this Rust function compiled in debug mode:\n"
            "```rust\n"
            "fn bsearch(arr: &[i32], target: i32) -> Option<usize> {\n"
            "    let mut lo: usize = 0;\n"
            "    let mut hi: usize = arr.len() - 1;\n"
            "    while lo <= hi {\n"
            "        let mid = lo + (hi - lo) / 2;\n"
            "        if arr[mid] == target { return Some(mid); }\n"
            "        if arr[mid] < target { lo = mid + 1; }\n"
            "        else { hi = mid - 1; }\n"
            "    }\n"
            "    None\n"
            "}\n"
            "```\n"
            "When called as `bsearch(&[10, 20, 30, 40], 5)`, what exact runtime bug happens, "
            "and on which line number (1-indexed within the snippet above) does it panic? "
            "End with:\n"
            "FINAL: line=<N>, bug=<underflow|overflow>"
        ),
        expected_desc="line=8, bug=underflow (or overflow for usize subtraction panic)",
        check=_check_regex_final(
            r"line\s*=\s*8\b.*bug\s*=\s*(?:underflow|overflow|subtract)"
        ),
    ),
    EvalPrompt(
        id="code_02_python_closure",
        category="code_bug_diagnosis",
        xray_diag=False,
        prompt=(
            "What exact integer does this Python 3 snippet print?\n"
            "```python\n"
            "def build():\n"
            "    fns = []\n"
            "    for i in range(4):\n"
            "        fns.append(lambda x, y=i: x + y + i)\n"
            "    return fns\n"
            "print(sum(f(10) for f in build()))\n"
            "```\n"
            "End with:\n"
            "FINAL: <integer>"
        ),
        expected_desc="58",
        check=_check_exact_int_final(58),
    ),
    EvalPrompt(
        id="code_03_zig_ring",
        category="code_bug_diagnosis",
        xray_diag=False,
        prompt=(
            "In Zig, consider:\n"
            "```zig\n"
            "fn ringCount(head: u8, tail: u8, cap: u8) u8 {\n"
            "    return (head -% tail) % cap;\n"
            "}\n"
            "```\n"
            "For a circular buffer of capacity `cap = 10` with `head = 2` and `tail = 9`, "
            "what value does `ringCount(2, 9, 10)` actually return in Zig, and what value "
            "should the true occupancy `(head + cap - tail) % cap` be? End with:\n"
            "FINAL: actual=<A>, expected=<E>"
        ),
        expected_desc="actual=9, expected=3",
        check=_check_regex_final(r"actual\s*=\s*9\b.*expected\s*=\s*3\b"),
    ),
    # ------------------------------------------------------------------
    # Category C: Arithmetic / algorithmic precision (3 prompts)
    # ------------------------------------------------------------------
    EvalPrompt(
        id="math_01_modexp",
        category="math_algorithmic",
        xray_diag=True,
        prompt=(
            "Compute the exact remainder of 3^2026 divided by 100 (i.e. 3^2026 mod 100). "
            "End with:\n"
            "FINAL: <integer>"
        ),
        expected_desc="29",
        check=_check_exact_int_final(29),
    ),
    EvalPrompt(
        id="math_02_grid_paths",
        category="math_algorithmic",
        xray_diag=False,
        prompt=(
            "How many lattice paths go from (0, 0) to (6, 4) moving only right (+1, 0) or "
            "up (0, +1) while NOT passing through (3, 2)? End with:\n"
            "FINAL: <integer>"
        ),
        expected_desc="110",
        check=_check_exact_int_final(110),
    ),
    EvalPrompt(
        id="math_03_heap_leaves",
        category="math_algorithmic",
        xray_diag=False,
        prompt=(
            "A complete binary heap is stored in a 0-indexed array of length 99 (root at index 0, "
            "children of i at 2*i+1 and 2*i+2). How many leaf nodes (zero children) does it have, "
            "and what is the index of the last non-leaf node? End with:\n"
            "FINAL: leaves=<N>, last_non_leaf=<M>"
        ),
        expected_desc="leaves=50, last_non_leaf=48",
        check=_check_regex_final(r"leaves\s*=\s*50\b.*last_non_leaf\s*=\s*48\b"),
    ),
    # ------------------------------------------------------------------
    # Category D: Concise direct Q&A / coding canaries (3 prompts)
    # ------------------------------------------------------------------
    EvalPrompt(
        id="canary_01_bitwise",
        category="concise_canary",
        xray_diag=True,
        prompt=(
            "What is the value of `(1 << 5) | (1 << 2)` in decimal and in hexadecimal? "
            "Be concise and end with:\n"
            "FINAL: dec=<D>, hex=<0xH>"
        ),
        expected_desc="dec=36, hex=0x24",
        check=_check_regex_final(r"dec\s*=\s*36\b.*hex\s*=\s*0x24\b"),
    ),
    EvalPrompt(
        id="canary_02_sql_null",
        category="concise_canary",
        xray_diag=False,
        prompt=(
            "In standard SQL (three-valued logic), what integer does this query return?\n"
            "`SELECT COUNT(*) FROM (VALUES (1), (NULL), (1), (2)) AS t(x) WHERE x <> 1;`\n"
            "End with:\n"
            "FINAL: <integer>"
        ),
        expected_desc="1",
        check=_check_exact_int_final(1),
    ),
    EvalPrompt(
        id="canary_03_chmod",
        category="concise_canary",
        xray_diag=False,
        prompt=(
            "In POSIX octal permissions, what 3-digit octal mode grants owner rwx, "
            "group r-x, and others r--? End with:\n"
            "FINAL: <3-digit octal>"
        ),
        expected_desc="754",
        check=_check_exact_int_final(754),
    ),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _self_verify() -> None:
    """Mathematically verify every ground-truth answer and fail-closed oracle edge cases."""
    # 1. Knights & Knaves uniqueness
    sols = []
    for a in (True, False):
        for b in (True, False):
            for c in (True, False):
                if (a == (not b)) and (b == (not c)) and (c == ((not a) and (not b))):
                    sols.append((a, b, c))
    _require(sols == [(False, True, False)], f"knights sols={sols}")

    # 2. Schedule uniqueness
    import itertools

    sched_sols = []
    for perm in itertools.permutations(["P", "Q", "R", "S", "T"]):
        pos = {j: i + 1 for i, j in enumerate(perm)}
        if (
            pos["P"] == 1
            and pos["S"] == 5
            and pos["Q"] == pos["T"] + 1
            and pos["Q"] < pos["R"] < pos["S"]
        ):
            sched_sols.append(perm)
    _require(sched_sols == [("P", "T", "Q", "R", "S")], f"sched={sched_sols}")

    # 3. PIN uniqueness
    pins = [
        (a, b, c)
        for a in range(10)
        for b in range(10)
        for c in range(10)
        if a + b + c == 15 and a == 2 * c and b == c + 3
    ]
    _require(pins == [(6, 6, 3)], f"pins={pins}")

    # 4. Rust snippet line 8 check
    rust_lines = [
        "fn bsearch(arr: &[i32], target: i32) -> Option<usize> {",
        "    let mut lo: usize = 0;",
        "    let mut hi: usize = arr.len() - 1;",
        "    while lo <= hi {",
        "        let mid = lo + (hi - lo) / 2;",
        "        if arr[mid] == target { return Some(mid); }",
        "        if arr[mid] < target { lo = mid + 1; }",
        "        else { hi = mid - 1; }",
    ]
    _require("hi = mid - 1" in rust_lines[7], "Rust line 8 mismatch")  # 1-indexed line 8

    # 5. Python closure
    def build():
        fns = []
        for i in range(4):
            fns.append(lambda x, y=i: x + y + i)
        return fns

    _require(sum(f(10) for f in build()) == 58, "Python closure mismatch")

    # 6. Zig u8 wrapping
    _require(((2 - 9) & 0xFF) % 10 == 9, "Zig wrapping actual mismatch")
    _require((2 + 10 - 9) % 10 == 3, "Zig wrapping expected mismatch")

    # 7. Modexp
    _require(pow(3, 2026, 100) == 29, "Modexp mismatch")

    # 8. Grid paths
    _require(math.comb(10, 4) - math.comb(5, 2) * math.comb(5, 2) == 110, "Grid paths mismatch")

    # 9. Binary heap of length 99
    non_leaves = [i for i in range(99) if 2 * i + 1 < 99]
    leaves = [i for i in range(99) if 2 * i + 1 >= 99]
    _require(len(leaves) == 50 and non_leaves[-1] == 48, "Heap leaves mismatch")

    # 10. Bitwise
    v = (1 << 5) | (1 << 2)
    _require(v == 36 and hex(v) == "0x24", "Bitwise mismatch")

    # 11. SQL NULL
    vals = [1, None, 1, 2]
    _require(sum(1 for x in vals if x is not None and x != 1) == 1, "SQL NULL mismatch")

    # 12. Chmod
    _require(0o754 == (7 << 6) | (5 << 3) | 4, "Chmod mismatch")

    # Verify positive/negative checks on oracle functions
    gold_samples = {
        "logic_01_knights": "FINAL: Alice=L, Bob=T, Carol=L",
        "logic_02_schedule": "FINAL: P, T, Q, R, S",
        "logic_03_pin": "FINAL: 663",
        "code_01_rust_underflow": "FINAL: line=8, bug=underflow",
        "code_02_python_closure": "FINAL: 58",
        "code_03_zig_ring": "FINAL: actual=9, expected=3",
        "math_01_modexp": "FINAL: 29",
        "math_02_grid_paths": "FINAL: 110",
        "math_03_heap_leaves": "FINAL: leaves=50, last_non_leaf=48",
        "canary_01_bitwise": "FINAL: dec=36, hex=0x24",
        "canary_02_sql_null": "FINAL: 1",
        "canary_03_chmod": "FINAL: 754",
    }
    by_id = {p.id: p for p in PROMPTS}
    for p in PROMPTS:
        _require(p.check(gold_samples[p.id]), f"gold failed for {p.id}")
        _require(not p.check(""), f"empty passed for {p.id}")
        _require(not p.check("FINAL: WRONG"), f"wrong passed for {p.id}")

    # Fail-closed negative controls: contradictory explicit FINAL: and bare integer without FINAL:
    _require(
        not by_id["logic_02_schedule"].check("Order is P, T, Q, R, S\nFINAL: P, Q, T, R, S"),
        "contradictory schedule FINAL: erroneously accepted",
    )
    _require(
        not by_id["logic_03_pin"].check("The PIN is 663\nFINAL: 662"),
        "contradictory PIN FINAL: erroneously accepted",
    )
    _require(
        not by_id["logic_03_pin"].check("663"),
        "bare 663 without FINAL: erroneously accepted",
    )
    _require(
        not by_id["logic_03_pin"].check("FINAL: 663 or 662"),
        "ambiguous multi-number FINAL: erroneously accepted",
    )
    _require(
        not by_id["code_02_python_closure"].check("58"),
        "bare 58 without FINAL: erroneously accepted",
    )
    # Astra Pass-3 strict anchored single-terminal FINAL: counterexamples
    _require(
        not by_id["logic_03_pin"].check("NOTFINAL: 663"),
        "unanchored NOTFINAL: 663 erroneously accepted",
    )
    _require(
        not by_id["logic_03_pin"].check("FINAL: 662\nFINAL: 663"),
        "multiple contradictory FINAL: lines erroneously accepted",
    )
    _require(
        not by_id["logic_03_pin"].check("FINAL: 663\nActually the PIN is 662"),
        "trailing contradictory line after FINAL: erroneously accepted",
    )
    _require(len(PROMPTS) == 12, f"expected 12 prompts, got {len(PROMPTS)}")
    _require(sum(1 for p in PROMPTS if p.xray_diag) == 4, "expected 4 diagnostic prompts")
    print("eval_suite self-verification PASSED (12/12 prompts mathematically proven + fail-closed checks)")


if __name__ == "__main__":
    _self_verify()
