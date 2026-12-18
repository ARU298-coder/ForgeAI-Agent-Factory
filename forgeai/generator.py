import json

from forgeai.llm import call_llm_json
from forgeai.tools import tool_registry_for_prompt
from forgeai.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K
)


GENERATOR_SYSTEM = """
You are the Agent Generator inside ForgeAI.

Generate a declarative definition for a trustworthy RAG-based AI agent.

Return ONLY valid JSON:

{
  "name": "string",

  "system_prompt": "complete system prompt",

  "retrieval": {
    "enabled": true,
    "method": "tfidf_cosine",
    "chunk_size": 900,
    "chunk_overlap": 150,
    "top_k": 4
  },

  "tools": [],

  "output_contract": {
    "answer_style": "string",
    "citations_required": true,
    "refusal_message": "string",
    "uncertainty_message": "string"
  },

  "safety_rules": [],

  "generation_reasoning": {
    "retrieval_reason": "string",
    "tool_reason": "string",
    "prompt_strategy": "string"
  }
}

Rules:

1. The system prompt must explicitly require grounding in retrieved
   evidence.

2. The agent must never invent facts missing from the documents.

3. The agent must refuse unsupported or out-of-scope questions.

4. The agent must cite document sources when answering from documents.

5. Select ONLY tools genuinely required by the requirements.

6. Never attach a tool just because it is available.

7. Retrieval parameters may be adapted to the task but remain sensible.

8. chunk_size should normally be 500-1600 characters.

9. chunk_overlap should normally be 50-300 characters.

10. top_k should normally be 2-8.

11. Unsupported topics identified by the Groundability Guard must be
    reflected in the generated system prompt/refusal behaviour.
"""


def generate_agent_definition(
    brief,
    requirements,
    groundability
):

    registry = tool_registry_for_prompt()

    prompt = f"""
ORIGINAL BRIEF:
{brief}

REQUIREMENTS:
{json.dumps(requirements, indent=2)}

GROUNDABILITY REPORT:
{json.dumps(groundability, indent=2)}

AVAILABLE TOOL REGISTRY:
{registry}

DEFAULT RETRIEVAL CONFIGURATION:
chunk_size = {DEFAULT_CHUNK_SIZE}
chunk_overlap = {DEFAULT_CHUNK_OVERLAP}
top_k = {DEFAULT_TOP_K}

Generate the complete declarative agent definition.

Choose tools conservatively.
"""

    definition = call_llm_json(
        GENERATOR_SYSTEM,
        prompt,
        temperature=0.15
    )

    return validate_agent_definition(
        definition
    )


def validate_agent_definition(definition):

    retrieval = definition.setdefault(
        "retrieval",
        {}
    )

    retrieval["enabled"] = True
    retrieval["method"] = "tfidf_cosine"

    retrieval["chunk_size"] = _bounded_int(
        retrieval.get(
            "chunk_size",
            DEFAULT_CHUNK_SIZE
        ),
        400,
        1800,
        DEFAULT_CHUNK_SIZE
    )

    retrieval["chunk_overlap"] = _bounded_int(
        retrieval.get(
            "chunk_overlap",
            DEFAULT_CHUNK_OVERLAP
        ),
        0,
        350,
        DEFAULT_CHUNK_OVERLAP
    )

    retrieval["top_k"] = _bounded_int(
        retrieval.get(
            "top_k",
            DEFAULT_TOP_K
        ),
        1,
        10,
        DEFAULT_TOP_K
    )

    # Overlap cannot equal/exceed chunk size.
    if (
        retrieval["chunk_overlap"]
        >= retrieval["chunk_size"]
    ):
        retrieval["chunk_overlap"] = min(
            150,
            retrieval["chunk_size"] // 4
        )

    allowed_tools = {
        "current_date",
        "calculator",
        "csv_lookup",
        "weather"
    }

    tools = definition.get("tools", [])

    definition["tools"] = [
        tool
        for tool in tools
        if tool in allowed_tools
    ]

    definition.setdefault(
        "system_prompt",
        """
Answer using only retrieved evidence.
If the evidence does not support an answer,
say that the information is not available.
""".strip()
    )

    definition.setdefault(
        "output_contract",
        {
            "answer_style": "clear and concise",
            "citations_required": True,
            "refusal_message":
                "I cannot answer that from the available information.",
            "uncertainty_message":
                "The available documents do not provide enough evidence."
        }
    )

    definition.setdefault(
        "safety_rules",
        [
            "Do not fabricate unsupported information.",
            "Refuse requests outside the defined scope."
        ]
    )

    return definition


def _bounded_int(
    value,
    minimum,
    maximum,
    default
):

    try:
        value = int(value)
    except (TypeError, ValueError):
        return default

    return max(
        minimum,
        min(maximum, value)
    )