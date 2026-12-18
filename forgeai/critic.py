import json

from forgeai.llm import call_llm_json
from forgeai.judge import evaluation_summary


CRITIC_SYSTEM = """
You are the Critic inside ForgeAI.

Analyze evaluation failures and recommend TARGETED fixes.

Do not regenerate the entire agent.

Return ONLY valid JSON:

{
  "dominant_failure": "retrieval_miss",
  "diagnosis": "string",
  "affected_cases": ["E001"],
  "recommended_changes": {
    "retrieval": {},
    "system_prompt_additions": [],
    "output_contract_changes": {}
  }
}

Allowed dominant failures:
- retrieval_miss
- prompt_defect
- hallucination
- wrong_refusal
- none

Rules:

RETRIEVAL MISS:
Change retrieval parameters such as top_k, chunk_size or overlap.

PROMPT DEFECT:
Add focused instructions to the existing system prompt.

HALLUCINATION:
Strengthen grounding and abstention rules.

WRONG REFUSAL:
Clarify when the agent should answer versus refuse.

Never replace the whole agent definition.
Never change unrelated settings.
"""


def analyze_failures(
    agent_definition,
    evaluation_results
):
    summary = evaluation_summary(
        evaluation_results
    )

    failures = []

    for result in evaluation_results:

        judgment = result["judgment"]

        if judgment.get("score", 0) < 75:
            failures.append({
                "id":
                    result["case"].get("id"),
                "question":
                    result["case"].get(
                        "question"
                    ),
                "expected_behavior":
                    result["case"].get(
                        "expected_behavior"
                    ),
                "answer":
                    result[
                        "agent_result"
                    ].get("answer"),
                "failure_category":
                    judgment.get(
                        "failure_category"
                    ),
                "explanation":
                    judgment.get(
                        "explanation"
                    )
            })

    if not failures:
        return {
            "dominant_failure": "none",
            "diagnosis":
                "No significant failures detected.",
            "affected_cases": [],
            "recommended_changes": {
                "retrieval": {},
                "system_prompt_additions": [],
                "output_contract_changes": {}
            }
        }

    prompt = f"""
CURRENT AGENT DEFINITION:
{json.dumps(agent_definition, indent=2)}

EVALUATION SUMMARY:
{json.dumps(summary, indent=2)}

FAILED CASES:
{json.dumps(failures, indent=2)}

Diagnose the failures and recommend the smallest targeted changes
that are likely to improve the next evaluation iteration.
"""

    return call_llm_json(
        CRITIC_SYSTEM,
        prompt,
        temperature=0.1,
        max_tokens=2500
    )