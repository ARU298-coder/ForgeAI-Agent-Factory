import json

from forgeai.llm import call_llm_json
from forgeai.documents import document_summary


INTAKE_SYSTEM = """
You are the Intake Interviewer inside ForgeAI, an AI-agent factory.

Your job is to convert a user's brief plus supplied documents into a
structured requirements specification for a new AI agent.

Be conservative. Never invent capabilities that are unsupported by
the brief or documents.

Return ONLY valid JSON using this structure:

{
  "agent_name": "string",
  "purpose": "string",
  "scope": ["string"],
  "audience": ["string"],
  "tone": "string",
  "must_answer": ["string"],
  "must_refuse": ["string"],
  "required_capabilities": ["string"],
  "clarifying_questions": ["string"],
  "assumptions": ["string"]
}

Rules:
- Ask at most 5 clarifying questions.
- Only ask questions that materially affect the agent.
- Infer obvious requirements when safe.
- must_answer must be grounded in supplied documents.
- must_refuse should include unsupported, unsafe, private, or
  clearly out-of-scope requests.
- Do not answer the brief itself.
"""


def generate_requirements(brief, documents, answers=None):

    docs = document_summary(documents)

    answers_text = (
        json.dumps(answers, indent=2)
        if answers
        else "No clarifying answers supplied."
    )

    prompt = f"""
USER BRIEF:
{brief}

AVAILABLE DOCUMENTS:
{docs}

CLARIFYING ANSWERS:
{answers_text}

Create the structured agent requirements.
"""

    requirements = call_llm_json(
        INTAKE_SYSTEM,
        prompt,
        temperature=0.1
    )

    questions = requirements.get(
        "clarifying_questions",
        []
    )

    requirements["clarifying_questions"] = questions[:5]

    return requirements