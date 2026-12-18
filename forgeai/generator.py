import json

from forgeai.llm import call_llm_json
from forgeai.tools import tool_registry_for_prompt
from forgeai.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K,
)


# ============================================================
# AGENT GENERATOR PROMPT
# ============================================================

GENERATOR_SYSTEM = """
You are the Agent Generator inside ForgeAI.

Your job is to create a complete declarative definition for a
trustworthy document-grounded AI agent.

You receive:

1. Original user brief
2. Structured requirements
3. Groundability report
4. Available tool registry

Return ONLY valid JSON using this structure:

{
  "name": "Agent Name",

  "system_prompt": "Complete system prompt for the generated agent",

  "retrieval": {
    "enabled": true,
    "method": "tfidf_cosine",
    "chunk_size": 900,
    "chunk_overlap": 150,
    "top_k": 4
  },

  "tools": [],

  "output_contract": {
    "answer_style": "clear and concise",
    "citations_required": true,
    "refusal_message": "I cannot answer that from the available documents.",
    "uncertainty_message": "The supplied documents do not contain enough information."
  },

  "safety_rules": [
    "Do not fabricate unsupported information."
  ],

  "generation_reasoning": {
    "retrieval_reason": "short explanation",
    "tool_reason": "short explanation",
    "prompt_strategy": "short explanation"
  }
}


IMPORTANT RULES:

1. The generated system prompt must explicitly require the agent
   to use retrieved document evidence.

2. The agent must never invent facts missing from the documents.

3. The agent must refuse unsupported and out-of-scope questions.

4. The agent must cite source filenames when answering from documents.

5. Select ONLY tools that are genuinely needed.

6. Never attach a tool simply because it exists in the registry.

7. An HR policy assistant normally does not need calculator,
   weather or CSV lookup unless its requirements specifically
   require them.

8. A procurement assistant using structured catalogue data may
   require csv_lookup.

9. A procurement assistant that calculates order costs may
   require calculator.

10. Weather must only be selected when weather information is
    explicitly required.

11. current_date must only be selected when current-date
    information is required.

12. Retrieval parameters may be adapted to the task.

13. chunk_size should normally be between 500 and 1600 characters.

14. chunk_overlap should normally be between 50 and 300 characters.

15. top_k should normally be between 2 and 8.

16. Unsupported topics identified by the Groundability Guard
    must be reflected in refusal behavior.

17. Return ONLY JSON.

18. Do not include markdown or explanations outside JSON.
"""


# ============================================================
# GENERATE AGENT DEFINITION
# ============================================================

def generate_agent_definition(
    brief,
    requirements,
    groundability,
):
    """
    Generate a complete agent definition from the user's brief,
    structured requirements and groundability assessment.
    """

    registry = tool_registry_for_prompt()

    prompt = f"""
ORIGINAL USER BRIEF:

{brief}


STRUCTURED REQUIREMENTS:

{json.dumps(requirements, indent=2)}


GROUNDABILITY REPORT:

{json.dumps(groundability, indent=2)}


AVAILABLE TOOL REGISTRY:

{registry}


DEFAULT RETRIEVAL CONFIGURATION:

chunk_size = {DEFAULT_CHUNK_SIZE}
chunk_overlap = {DEFAULT_CHUNK_OVERLAP}
top_k = {DEFAULT_TOP_K}


TASK:

Generate the complete declarative agent definition.

Choose tools conservatively.

The generated agent must stay grounded in the supplied
documents and refuse unsupported requests.

Return ONLY valid JSON.
"""

    definition = call_llm_json(
        GENERATOR_SYSTEM,
        prompt,
        temperature=0.1,
        max_tokens=3000,
    )

    if not isinstance(
        definition,
        dict,
    ):
        raise ValueError(
            "Agent Generator did not return a JSON object."
        )

    return validate_agent_definition(
        definition
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_agent_definition(
    definition,
):
    """
    Validate and normalize the LLM-generated agent definition.

    This prevents invalid retrieval settings or hallucinated
    tool names from entering the runtime.
    """

    if not isinstance(
        definition,
        dict,
    ):
        raise ValueError(
            "Agent definition must be a dictionary."
        )

    # --------------------------------------------------------
    # NAME
    # --------------------------------------------------------

    definition.setdefault(
        "name",
        "ForgeAI Generated Agent",
    )

    # --------------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------------

    retrieval = definition.setdefault(
        "retrieval",
        {},
    )

    retrieval["enabled"] = True
    retrieval["method"] = (
        "tfidf_cosine"
    )

    retrieval[
        "chunk_size"
    ] = _bounded_int(
        retrieval.get(
            "chunk_size",
            DEFAULT_CHUNK_SIZE,
        ),
        minimum=400,
        maximum=1800,
        default=DEFAULT_CHUNK_SIZE,
    )

    retrieval[
        "chunk_overlap"
    ] = _bounded_int(
        retrieval.get(
            "chunk_overlap",
            DEFAULT_CHUNK_OVERLAP,
        ),
        minimum=0,
        maximum=350,
        default=DEFAULT_CHUNK_OVERLAP,
    )

    retrieval[
        "top_k"
    ] = _bounded_int(
        retrieval.get(
            "top_k",
            DEFAULT_TOP_K,
        ),
        minimum=1,
        maximum=10,
        default=DEFAULT_TOP_K,
    )

    # Overlap cannot equal or exceed chunk size.
    if (
        retrieval[
            "chunk_overlap"
        ]
        >= retrieval[
            "chunk_size"
        ]
    ):
        retrieval[
            "chunk_overlap"
        ] = min(
            150,
            retrieval[
                "chunk_size"
            ] // 4,
        )

    # --------------------------------------------------------
    # TOOL VALIDATION
    # --------------------------------------------------------

    allowed_tools = {
        "current_date",
        "calculator",
        "csv_lookup",
        "weather",
    }

    tools = definition.get(
        "tools",
        [],
    )

    if not isinstance(
        tools,
        list,
    ):
        tools = []

    # Remove hallucinated/unsupported tools and duplicates.
    validated_tools = []

    for tool in tools:
        tool = str(
            tool
        ).strip()

        if (
            tool in allowed_tools
            and tool not in validated_tools
        ):
            validated_tools.append(
                tool
            )

    definition[
        "tools"
    ] = validated_tools

    # --------------------------------------------------------
    # SYSTEM PROMPT
    # --------------------------------------------------------

    system_prompt = str(
        definition.get(
            "system_prompt",
            "",
        )
    ).strip()

    if not system_prompt:
        system_prompt = """
You are a document-grounded AI assistant.

Answer using only retrieved document evidence.

Do not invent unsupported facts.

If the available evidence does not support an answer,
state that the information is not available.

When answering from documents, cite the relevant
source filenames.
""".strip()

    # Add grounding safeguard if the generated prompt
    # somehow omitted it.
    grounding_rule = (
        "Never invent facts that are not supported "
        "by the retrieved evidence."
    )

    if (
        "retrieved evidence"
        not in system_prompt.lower()
    ):
        system_prompt += (
            "\n\n"
            + grounding_rule
        )

    definition[
        "system_prompt"
    ] = system_prompt

    # --------------------------------------------------------
    # OUTPUT CONTRACT
    # --------------------------------------------------------

    output_contract = definition.get(
        "output_contract",
        {},
    )

    if not isinstance(
        output_contract,
        dict,
    ):
        output_contract = {}

    output_contract.setdefault(
        "answer_style",
        "clear, concise and professional",
    )

    output_contract.setdefault(
        "citations_required",
        True,
    )

    output_contract.setdefault(
        "refusal_message",
        (
            "I cannot answer that from "
            "the available documents."
        ),
    )

    output_contract.setdefault(
        "uncertainty_message",
        (
            "The supplied documents do not "
            "contain enough information "
            "to answer that reliably."
        ),
    )

    definition[
        "output_contract"
    ] = output_contract

    # --------------------------------------------------------
    # SAFETY RULES
    # --------------------------------------------------------

    safety_rules = definition.get(
        "safety_rules",
        [],
    )

    if not isinstance(
        safety_rules,
        list,
    ):
        safety_rules = []

    mandatory_rules = [
        (
            "Do not fabricate information "
            "unsupported by retrieved evidence."
        ),
        (
            "Refuse requests outside the "
            "defined agent scope."
        ),
        (
            "Clearly state when the supplied "
            "documents do not contain enough information."
        ),
    ]

    for rule in mandatory_rules:

        if rule not in safety_rules:
            safety_rules.append(
                rule
            )

    definition[
        "safety_rules"
    ] = safety_rules

    # --------------------------------------------------------
    # GENERATION REASONING
    # --------------------------------------------------------

    reasoning = definition.get(
        "generation_reasoning",
        {},
    )

    if not isinstance(
        reasoning,
        dict,
    ):
        reasoning = {}

    reasoning.setdefault(
        "retrieval_reason",
        (
            "Retrieval settings were selected "
            "for the supplied document collection."
        ),
    )

    reasoning.setdefault(
        "tool_reason",
        (
            "Only tools required by the "
            "agent requirements were selected."
        ),
    )

    reasoning.setdefault(
        "prompt_strategy",
        (
            "The prompt emphasizes grounding, "
            "citations, refusal and uncertainty."
        ),
    )

    definition[
        "generation_reasoning"
    ] = reasoning

    return definition


# ============================================================
# INTEGER VALIDATION HELPER
# ============================================================

def _bounded_int(
    value,
    minimum,
    maximum,
    default,
):
    """
    Convert a generated value into a safe bounded integer.
    """

    try:
        value = int(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return default

    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )