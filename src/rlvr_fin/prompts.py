"""The one prompt format used everywhere: zero-shot evaluation, SFT data and GRPO.

All four models are compared on identical prompts. If the training data and the
evaluation used different wording, a difference between models could come from
the wording instead of the training. So every script builds its messages here.
"""

# Two conventions are stated outright because the first baseline showed the
# model guessing them: write negatives (a decrease, or a value shown in
# parentheses) with a minus sign rather than as a magnitude, and round only the
# final answer, since rounding intermediate results can shift it by a unit.
SYSTEM_PROMPT = (
    "You answer questions about financial tables. "
    "Work through the calculation briefly, step by step. "
    "Keep full precision in intermediate steps and round only the final answer. "
    "Then give the result on a final line in exactly this form:\n"
    "Answer: <number>\n"
    "Write the number without units, currency symbols or thousands separators. "
    "Write a negative number, such as a decrease or a value shown in parentheses, "
    "with a leading minus sign, for example -139."
)


def build_messages(table: str, question: str) -> list[dict[str, str]]:
    """Chat messages for one item. The model's chat template turns these into tokens."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{table}\n\nQuestion: {question}"},
    ]
