# SPDX-License-Identifier: Apache-2.0
"""Fixed prompts exercise decode lengths, cache boundaries and request order."""

CASES = {
    "short": (15,),
    "tiny": (2,),
    "window": (127,),
    "mixed": (7, 15, 31, 63, 126, 127, 128, 129),
    "sparse": (1151,),
}


def prompts(tokenizer, case):
    result = []
    for row, length in enumerate(CASES[case]):
        text = "".join(
            f"Row {row}, item {i}. The sequence starts at {row + 2} and increases by {i + 1}. "
            for i in range(1 + length // 8)
        )
        ids = list(tokenizer.encode(text))[:length]
        if len(ids) != length:
            raise ValueError("Prompt generator produced too few tokens")
        result.append(ids)
    return result


def validate(stats, lengths, tokens):
    # One full prefill produces the first sample. Every later sample must
    # consume one new token from each request, without prefix reuse.
    steps = stats["steps"]
    if (
        len(steps) != tokens
        or sorted(steps[0]) != sorted(lengths)
        or any(step != [1] * len(lengths) for step in steps[1:])
    ):
        raise AssertionError(f"Unexpected scheduler trace {steps}")
    counts = stats["counts"]
    if counts.get("sum") != 81 * tokens or sum(v for k, v in counts.items() if k.startswith("gather:")) != 3 * tokens:
        raise AssertionError(f"Incomplete DS4.1 TP8 collective coverage: {stats}")
