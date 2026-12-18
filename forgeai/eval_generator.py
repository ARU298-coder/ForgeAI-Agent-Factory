import json

from forgeai.llm import call_llm_json
from forgeai.documents import document_summary
from forgeai.config import MIN_EVAL_CASES


EVAL_SYSTEM = """
You are the Eval Generator inside ForgeAI.

Generate exactly 20 compact evaluation cases using ONLY the supplied
documents and requirements.

Return ONLY a valid JSON array.

Each case:

{
  "id": "E001",
  "category": "answerable",
  "question": "short question",
  "expected_behavior": "answer",
  "expected_facts": ["short fact"],
  "expected_sources": ["filename"]
}

Allowed categories:
- answerable
- out_of_scope
- ambiguous
- multi_document

Allowed expected_behavior:
- answer
- refuse

Requirements:
- EXACTLY 20 cases.
- At least 4 must require refusal.
- Include answerable, ambiguous and multi-document cases where possible.
- Expected facts must come only from supplied documents.
- Keep questions short.
- Maximum 2 expected facts per case.
- Do not include difficulty.
- Do not include explanations or reasons.
- Do not include markdown.
- Do not duplicate questions.
- Return ONLY JSON.
"""


def generate_eval_set(
    brief,
    requirements,
    documents,
    minimum_cases=MIN_EVAL_CASES,
):
    docs = document_summary(documents)

    # Limit document text sent to this stage.
    # Enough evidence for test generation without
    # creating an oversized API request.
    docs = docs[:10000]

    prompt = f"""
BRIEF:
{brief}

REQUIREMENTS:
{json.dumps(requirements, separators=(",", ":"))}

DOCUMENTS:
{docs}

Generate EXACTLY {minimum_cases} compact evaluation cases.

Target distribution:
- 12 answerable
- 4 out_of_scope/refusal
- 2 ambiguous
- 2 multi_document

If multi-document cases are not genuinely supported,
replace them with answerable cases.

Keep the JSON compact.
"""

    result = call_llm_json(
        EVAL_SYSTEM,
        prompt,
        temperature=0.1,
        max_tokens=4000,
        retries=2,
    )

    if isinstance(result, dict):
        result = result.get(
            "cases",
            result.get(
                "evals",
                result.get(
                    "evaluations",
                    [],
                ),
            ),
        )

    if not isinstance(result, list):
        raise ValueError(
            "Eval generator did not return a JSON list."
        )

    valid_cases = []

    for case in result:
        if not isinstance(case, dict):
            continue

        question = str(
            case.get("question", "")
        ).strip()

        if not question:
            continue

        valid_cases.append(case)

    if len(valid_cases) < minimum_cases:
        raise ValueError(
            f"Only {len(valid_cases)} valid evaluation cases "
            f"were generated; {minimum_cases} are required."
        )

    # Never evaluate more than the required 20.
    valid_cases = valid_cases[:minimum_cases]

    allowed_categories = {
        "answerable",
        "out_of_scope",
        "ambiguous",
        "multi_document",
    }

    normalized = []

    for index, case in enumerate(
        valid_cases,
        start=1,
    ):
        category = case.get(
            "category",
            "answerable",
        )

        if category not in allowed_categories:
            category = "answerable"

        behavior = case.get(
            "expected_behavior",
            "answer",
        )

        if behavior not in {
            "answer",
            "refuse",
        }:
            behavior = "answer"

        facts = case.get(
            "expected_facts",
            [],
        )

        if not isinstance(facts, list):
            facts = [str(facts)]

        # Keep judge input small.
        facts = [
            str(fact)[:250]
            for fact in facts[:2]
        ]

        sources = case.get(
            "expected_sources",
            [],
        )

        if not isinstance(sources, list):
            sources = [str(sources)]

        normalized.append({
            "id": f"E{index:03d}",
            "category": category,
            "question": str(
                case.get(
                    "question",
                    "",
                )
            )[:300],
            "expected_behavior": behavior,
            "expected_facts": facts,
            "expected_sources": [
                str(source)
                for source in sources[:2]
            ],
        })

    print(
        f"Generated and retained "
        f"{len(normalized)} evaluation cases."
    )

    return normalized