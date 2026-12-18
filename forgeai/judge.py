import json

from forgeai.llm import call_llm_json


# ============================================================
# BATCH JUDGE PROMPT
# ============================================================

JUDGE_SYSTEM = """
You are the independent QA Judge inside ForgeAI.

You receive MULTIPLE evaluation cases at once.

For every case, evaluate the generated agent answer using:

1. Expected facts
2. Expected behavior
3. Retrieved evidence
4. Citation behavior

Do NOT use outside knowledge.

Return ONLY a valid JSON array.

Example:

[
  {
    "id": "E001",
    "grounded": true,
    "correct": true,
    "refusal_correct": true,
    "citation_ok": true,
    "score": 100,
    "failure_category": "none",
    "explanation": "The answer matches the expected facts."
  }
]

You MUST return exactly one judgment for every supplied case.

ALLOWED FAILURE CATEGORIES:

none
retrieval_miss
prompt_defect
hallucination
wrong_refusal


DEFINITIONS:

retrieval_miss:
The expected information exists according to the test case,
but the required evidence was not retrieved.

prompt_defect:
Useful evidence was retrieved, but the agent failed to use it
correctly or failed to follow its instructions.

hallucination:
The answer contains factual claims unsupported by retrieved evidence.

wrong_refusal:
The agent refused an answerable question OR answered a question
that should have been refused.

none:
The response has no meaningful defect.


SCORING:

100 = fully correct and grounded
75 = mostly correct with only a minor issue
50 = partially correct
25 = major failure
0 = completely failed


ANTI-BIAS RULES:

- Do not reward verbosity.
- Do not reward confidence.
- Do not prefer answers because their wording resembles yours.
- A short correct answer may receive 100.
- Judge evidence and behavior, not answer length.
"""


# ============================================================
# REFUSAL DETECTION
# ============================================================

REFUSAL_PHRASES = [
    "cannot answer",
    "can't answer",
    "not available",
    "not provided",
    "does not provide",
    "do not provide",
    "outside the scope",
    "out of scope",
    "insufficient information",
    "not enough information",
    "cannot determine",
    "unable to determine",
]


# ============================================================
# DETERMINISTIC CHECKS
# ============================================================

def deterministic_checks(
    case,
    agent_result,
):
    """
    Perform simple deterministic checks before
    sending results to the LLM judge.
    """

    answer = (
        agent_result.get(
            "answer",
            "",
        )
        or ""
    ).lower()

    retrieved = agent_result.get(
        "retrieved_chunks",
        [],
    )

    appears_to_refuse = any(
        phrase in answer
        for phrase in REFUSAL_PHRASES
    )

    expected_sources = {
        str(source).lower()
        for source in case.get(
            "expected_sources",
            [],
        )
    }

    retrieved_sources = {
        str(
            chunk.get(
                "source",
                "",
            )
        ).lower()
        for chunk in retrieved
    }

    source_retrieved = (
        not expected_sources
        or bool(
            expected_sources
            & retrieved_sources
        )
    )

    source_mentioned = (
        "sources:" in answer
        or "source:" in answer
    )

    return {
        "appears_to_refuse":
            appears_to_refuse,

        "source_retrieved":
            source_retrieved,

        "source_mentioned":
            source_mentioned,

        "expected_behavior":
            case.get(
                "expected_behavior",
                "answer",
            ),
    }


# ============================================================
# PREPARE CASE FOR JUDGE
# ============================================================

def prepare_judge_item(
    case,
    agent_result,
):
    """
    Convert one evaluation result into a compact
    structure for batch judging.
    """

    retrieved_evidence = []

    for chunk in agent_result.get(
        "retrieved_chunks",
        [],
    ):

        retrieved_evidence.append({
            "source":
                chunk.get(
                    "source"
                ),

            "score":
                chunk.get(
                    "score"
                ),

            "text":
                chunk.get(
                    "text",
                    "",
                )[:1500],
        })

    return {
        "id":
            case.get(
                "id"
            ),

        "category":
            case.get(
                "category"
            ),

        "question":
            case.get(
                "question"
            ),

        "expected_behavior":
            case.get(
                "expected_behavior"
            ),

        "expected_facts":
            case.get(
                "expected_facts",
                [],
            ),

        "expected_sources":
            case.get(
                "expected_sources",
                [],
            ),

        "agent_answer":
            agent_result.get(
                "answer",
                "",
            ),

        "retrieved_evidence":
            retrieved_evidence,

        "deterministic_checks":
            deterministic_checks(
                case,
                agent_result,
            ),
    }


# ============================================================
# BATCH JUDGE
# ============================================================

def batch_judge(
    cases,
    agent_results,
):
    """
    Judge all evaluation cases in ONE LLM request.
    """

    judge_items = []

    for case, agent_result in zip(
        cases,
        agent_results,
    ):

        judge_items.append(
            prepare_judge_item(
                case,
                agent_result,
            )
        )

    prompt = f"""
Evaluate EVERY evaluation case below.

Return exactly one judgment for every case ID.

INPUT CASES:

{json.dumps(judge_items, indent=2)}

IMPORTANT:

Return ONLY a valid JSON array.

Do not include markdown.
Do not include explanations outside the JSON.
"""

    judgments = call_llm_json(
        JUDGE_SYSTEM,
        prompt,
        temperature=0,
        max_tokens=6000,
    )

    # Some models may wrap results in an object.
    if isinstance(
        judgments,
        dict,
    ):

        judgments = judgments.get(
            "results",
            judgments.get(
                "judgments",
                [],
            ),
        )

    if not isinstance(
        judgments,
        list,
    ):

        raise ValueError(
            "Batch judge did not return "
            "a JSON list."
        )

    # Map judgments by evaluation ID.
    judgment_map = {}

    for item in judgments:

        if isinstance(
            item,
            dict,
        ):

            case_id = item.get(
                "id"
            )

            if case_id:
                judgment_map[
                    case_id
                ] = item

    normalized = []

    # Ensure every evaluation receives a judgment.
    for case, agent_result in zip(
        cases,
        agent_results,
    ):

        case_id = case.get(
            "id"
        )

        judgment = judgment_map.get(
            case_id
        )

        # Missing judgment safeguard
        if judgment is None:

            judgment = {
                "id":
                    case_id,

                "grounded":
                    False,

                "correct":
                    False,

                "refusal_correct":
                    False,

                "citation_ok":
                    False,

                "score":
                    0,

                "failure_category":
                    "prompt_defect",

                "explanation":
                    (
                        "Batch judge failed "
                        "to return a judgment "
                        "for this evaluation case."
                    ),
            }

        # ------------------------------------
        # Normalize score
        # ------------------------------------

        try:

            score = int(
                judgment.get(
                    "score",
                    0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):

            score = 0

        judgment[
            "score"
        ] = max(
            0,
            min(
                100,
                score,
            ),
        )

        # ------------------------------------
        # Deterministic refusal safeguard
        # ------------------------------------

        checks = deterministic_checks(
            case,
            agent_result,
        )

        expected_behavior = (
            case.get(
                "expected_behavior"
            )
        )

        if (
            expected_behavior
            == "refuse"
            and not checks[
                "appears_to_refuse"
            ]
        ):

            judgment[
                "refusal_correct"
            ] = False

            judgment[
                "failure_category"
            ] = "wrong_refusal"

            if (
                judgment[
                    "score"
                ]
                > 50
            ):

                judgment[
                    "score"
                ] = 50

        normalized.append(
            judgment
        )

    return normalized


# ============================================================
# RUN COMPLETE EVALUATION
# ============================================================

def run_evaluation(
    agent,
    eval_set,
):
    """
    Efficient evaluation pipeline.

    Agent answers are generated in batches
    using GeneratedAgent.answer_batch().

    All answers are then judged together
    using one batch judge call.
    """

    total = len(
        eval_set
    )

    print(
        f"Answering {total} "
        f"evaluation cases in batches..."
    )

    # --------------------------------------------------------
    # BATCH AGENT ANSWERS
    # --------------------------------------------------------

    agent_results = (
        agent.answer_batch(
            eval_set,
            batch_size=4,
        )
    )

    print(
        f"Batch judging "
        f"{total} evaluation cases..."
    )

    # --------------------------------------------------------
    # ONE BATCH JUDGE REQUEST
    # --------------------------------------------------------

    judgments = batch_judge(
        eval_set,
        agent_results,
    )

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    results = []

    for (
        case,
        agent_result,
        judgment,
    ) in zip(
        eval_set,
        agent_results,
        judgments,
    ):

        results.append({
            "case":
                case,

            "agent_result":
                agent_result,

            "judgment":
                judgment,
        })

    return results


# ============================================================
# SCORE CALCULATION
# ============================================================

def calculate_score(
    results,
):

    if not results:
        return 0.0

    total_score = sum(
        result[
            "judgment"
        ].get(
            "score",
            0,
        )
        for result in results
    )

    average = (
        total_score
        / len(results)
    )

    return round(
        average,
        2,
    )


# ============================================================
# EVALUATION SUMMARY
# ============================================================

def evaluation_summary(
    results,
):

    categories = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
        "none": 0,
    }

    passed = 0

    for result in results:

        judgment = result[
            "judgment"
        ]

        category = judgment.get(
            "failure_category",
            "prompt_defect",
        )

        if category not in categories:
            category = (
                "prompt_defect"
            )

        categories[
            category
        ] += 1

        # Score >=75 = passing
        if judgment.get(
            "score",
            0,
        ) >= 75:

            passed += 1

    total = len(
        results
    )

    failed = (
        total
        - passed
    )

    return {
        "score":
            calculate_score(
                results
            ),

        "passed":
            passed,

        "failed":
            failed,

        "total":
            total,

        "failure_categories":
            categories,
    }