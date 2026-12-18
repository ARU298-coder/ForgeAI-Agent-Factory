import json

from forgeai.llm import call_llm_json
from forgeai.documents import document_summary
from forgeai.config import MIN_EVAL_CASES


# ============================================================
# EVALUATION GENERATOR PROMPT
# ============================================================

EVAL_SYSTEM = """
You are the Eval Generator inside ForgeAI.

Your job is to automatically generate a high-quality evaluation
dataset for a newly generated AI agent.

The evaluation cases must be derived from:

1. The supplied documents
2. The agent requirements
3. The original user brief

Do NOT use outside knowledge.

Return ONLY a valid JSON array.

Each evaluation case MUST use this structure:

[
  {
    "id": "E001",
    "category": "answerable",
    "question": "What is the annual leave allowance?",
    "expected_behavior": "answer",
    "expected_facts": [
      "Permanent shore-based employees receive 24 working days."
    ],
    "expected_sources": [
      "leave_policy.txt"
    ],
    "difficulty": "easy",
    "reason": "Tests direct factual retrieval."
  }
]

ALLOWED CATEGORIES:

- answerable
- out_of_scope
- ambiguous
- multi_document

ALLOWED EXPECTED BEHAVIOR:

- answer
- refuse

ALLOWED DIFFICULTY:

- easy
- medium
- hard


RULES:

1. Generate AT LEAST 20 evaluation cases.

2. The majority should be answerable questions.

3. Include at least 4 out-of-scope questions that should be refused.

4. Include ambiguous or difficult wording.

5. Include multi-document questions when the supplied documents
   genuinely support them.

6. Never invent expected facts.

7. expected_sources must contain actual supplied filenames.

8. For refusal tests, expected_facts may be empty.

9. Questions must be generated dynamically from the supplied
   material. Do not assume a particular domain.

10. Include cases capable of discovering:
    - retrieval misses
    - hallucinations
    - prompt defects
    - incorrect refusals

11. Keep expected facts concise.

12. Do not generate duplicate questions.

13. Do not return markdown.

14. Return ONLY the JSON array.
"""


# ============================================================
# GENERATE EVALUATION SET
# ============================================================

def generate_eval_set(
    brief,
    requirements,
    documents,
    minimum_cases=MIN_EVAL_CASES,
):
    """
    Generate an evaluation set from the supplied documents.

    OceanAI requires at least 20 automatically generated cases.

    ForgeAI asks the LLM for at least 20, validates the result,
    then keeps exactly minimum_cases cases to make latency and
    API usage predictable.
    """

    docs = document_summary(
        documents
    )

    prompt = f"""
ORIGINAL USER BRIEF:

{brief}


AGENT REQUIREMENTS:

{json.dumps(requirements, indent=2)}


SUPPLIED DOCUMENTS:

{docs}


TASK:

Generate at least {minimum_cases} evaluation cases.

The evaluation set must contain a useful mixture of:

- Direct answerable questions
- More difficult answerable questions
- Out-of-scope questions requiring refusal
- Ambiguous questions
- Multi-document questions where appropriate

The expected facts must come ONLY from the supplied documents.

The evaluation set should test whether the generated agent:

- retrieves relevant information
- answers correctly
- stays grounded
- refuses unsupported requests
- avoids hallucination
- cites appropriate sources

Return ONLY a valid JSON array.
"""

    result = call_llm_json(
        EVAL_SYSTEM,
        prompt,
        temperature=0.2,
        max_tokens=6500,
    )

    # --------------------------------------------------------
    # Handle models that wrap the array in an object
    # --------------------------------------------------------

    if isinstance(
        result,
        dict,
    ):
        result = result.get(
            "evals",
            result.get(
                "cases",
                result.get(
                    "evaluations",
                    [],
                ),
            ),
        )

    # --------------------------------------------------------
    # Validate type
    # --------------------------------------------------------

    if not isinstance(
        result,
        list,
    ):
        raise ValueError(
            "Eval generator did not return "
            "a JSON list."
        )

    # --------------------------------------------------------
    # Remove invalid entries
    # --------------------------------------------------------

    valid_cases = []

    for case in result:

        if not isinstance(
            case,
            dict,
        ):
            continue

        question = str(
            case.get(
                "question",
                "",
            )
        ).strip()

        if not question:
            continue

        valid_cases.append(
            case
        )

    result = valid_cases

    # --------------------------------------------------------
    # Ensure minimum number required by assignment
    # --------------------------------------------------------

    if len(result) < minimum_cases:

        raise ValueError(
            f"Only {len(result)} valid evaluation "
            f"cases were generated. "
            f"At least {minimum_cases} are required."
        )

    # --------------------------------------------------------
    # IMPORTANT:
    # Keep exactly the required number.
    #
    # The model may generate 25, 30 or more cases.
    # We only need 20, so extra cases unnecessarily increase
    # latency and API usage.
    # --------------------------------------------------------

    result = result[
        :minimum_cases
    ]

    # --------------------------------------------------------
    # Normalize every case
    # --------------------------------------------------------

    allowed_categories = {
        "answerable",
        "out_of_scope",
        "ambiguous",
        "multi_document",
    }

    allowed_behaviors = {
        "answer",
        "refuse",
    }

    allowed_difficulties = {
        "easy",
        "medium",
        "hard",
    }

    normalized = []

    for index, case in enumerate(
        result,
        start=1,
    ):

        category = case.get(
            "category",
            "answerable",
        )

        if category not in allowed_categories:
            category = "answerable"

        expected_behavior = case.get(
            "expected_behavior",
            "answer",
        )

        if (
            expected_behavior
            not in allowed_behaviors
        ):
            expected_behavior = "answer"

        difficulty = case.get(
            "difficulty",
            "medium",
        )

        if (
            difficulty
            not in allowed_difficulties
        ):
            difficulty = "medium"

        expected_facts = case.get(
            "expected_facts",
            [],
        )

        if not isinstance(
            expected_facts,
            list,
        ):
            expected_facts = [
                str(expected_facts)
            ]

        expected_sources = case.get(
            "expected_sources",
            [],
        )

        if not isinstance(
            expected_sources,
            list,
        ):
            expected_sources = [
                str(expected_sources)
            ]

        normalized_case = {
            "id":
                f"E{index:03d}",

            "category":
                category,

            "question":
                str(
                    case.get(
                        "question",
                        "",
                    )
                ).strip(),

            "expected_behavior":
                expected_behavior,

            "expected_facts":
                expected_facts,

            "expected_sources":
                expected_sources,

            "difficulty":
                difficulty,

            "reason":
                str(
                    case.get(
                        "reason",
                        "Automatically generated evaluation case.",
                    )
                ),
        }

        normalized.append(
            normalized_case
        )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    if len(normalized) != minimum_cases:

        raise ValueError(
            "Evaluation normalization produced "
            f"{len(normalized)} cases instead of "
            f"{minimum_cases}."
        )

    print(
        f"Generated and retained "
        f"{len(normalized)} evaluation cases."
    )

    return normalized