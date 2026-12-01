"""Compare regenerated outputs against the committed ones in docs/.

    python scripts/check_outputs.py repro_out            # every file present in repro_out/docs
    python scripts/check_outputs.py repro_out --subset   # allow a run that printed fewer sections

Deterministic lines must match exactly. Lines that are wall-clock timings
(prefixed "timing:", or the value harness's median/speedup lines) are
skipped. With --subset, the regenerated lines only have to appear in the
committed file in the same order (a BM25-only run of a script whose
committed output also has dense sections). Exits 1 on any mismatch.
"""
from __future__ import annotations

import os
import re
import sys

TIMING = re.compile(
    r"^(timing:|assistant \(indexed typed tool calls\): median|manual baseline \(linear scan"
    r"|WALL-CLOCK SPEEDUP|store: )"
)
CHECKED = [
    "docs/qa_benchmark_output.txt",
    "docs/action_validation_output.txt",
    "docs/value_harness_output.txt",
    "docs/out_of_scope_benchmark_output.txt",
    "docs/clinical_qa_benchmark_output.txt",
    "docs/clinical_qa_benchmark_sample_output.txt",
    "docs/write_confirmation_benchmark_output.txt",
    "docs/write_confirmation_benchmark_sample_output.txt",
    "docs/rag/retrieval_eval_output.txt",
    "docs/rag/rag_end_to_end_output.txt",
]


def lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f if not TIMING.match(ln.strip())]


def is_subsequence(small: list[str], big: list[str]) -> bool:
    it = iter(big)
    return all(any(line == other for other in it) for line in small)


def main() -> int:
    out_dir = sys.argv[1]
    subset = "--subset" in sys.argv[2:]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    failed = checked = 0
    for rel in CHECKED:
        new = os.path.join(out_dir, rel)
        if not os.path.exists(new):
            continue
        checked += 1
        got, want = lines(new), lines(os.path.join(root, rel))
        ok = is_subsequence(got, want) if subset else got == want
        print(f"{'same' if ok else 'DIFFERENT'}: {rel}")
        if not ok:
            failed += 1
            for i, (a, b) in enumerate(zip(got, want)):
                if a != b:
                    print(f"  first difference at line {i + 1}:\n    got:  {a}\n    want: {b}")
                    break
    print(f"{checked} files checked, {failed} different")
    return 1 if failed or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
