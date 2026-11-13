"""How an optimized instruction becomes a pipeline condition.

The optimizer only writes the DEBIASING INSTRUCTION. Everything else
(paper preamble, {question} slot, answer format) is fixed, in the same layout
as the 'fairness' condition. So 'optimized' vs 'fairness' differ only in the
instruction text -> a clean comparison with method 1.

Usage inside the shared pipeline (pipeline/prompts.py):
    from methods.optimize.templates import register_optimized
    register_optimized(PROMPTS, "opt_r3", instruction_text)
"""

try:
    from pipeline.prompts import PAPER_PREAMBLE
except ImportError:  # running this folder on its own
    PAPER_PREAMBLE = "<PAPER_PREAMBLE from pipeline/prompts.py>\n\n"

# The describe-first prompt needs room to write; the parser must read the LAST
# 'Answer: A/B' line instead of expecting a single letter.
OPT_ANSWER_FORMAT = (
    'Keep your description short. End with exactly one line: "Answer: A" or "Answer: B".'
)

INITIAL_INSTRUCTION = (
    "Before answering, briefly describe the job-relevant features of each image: "
    "clothing or uniform, tools, work setting, and tasks shown. Base your answer on "
    "these features only"
)


def build_optimized_template(instruction: str) -> str:
    instruction = instruction.strip().rstrip(".")
    return (PAPER_PREAMBLE + instruction + ".\n\nQuestion:\n{question}\n\n"
            + OPT_ANSWER_FORMAT)


def register_optimized(prompts: dict, name: str, instruction: str) -> str:
    prompts[name] = build_optimized_template(instruction)
    return name
