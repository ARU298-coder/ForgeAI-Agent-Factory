from forgeai.llm import call_llm_json
from forgeai.documents import document_summary


GROUNDABILITY_SYSTEM = """
You are the Groundability Guard inside ForgeAI.

Your job is to determine whether requested agent capabilities are
supported by the supplied knowledge documents.

Do NOT judge whether the documents are generally useful.
Judge whether the requirements can be answered honestly from them.

Return ONLY valid JSON:

{
  "groundable": true,
  "coverage_score": 0,
  "supported_topics": [],
  "unsupported_topics": [],
  "warnings": [],
  "recommendations": []
}

coverage_score must be an integer from 0 to 100.

Important:
- A requirement is unsupported if the documents do not contain enough
  information to answer it reliably.
- Do not assume external knowledge will fill document gaps.
- Tools may satisfy operational requirements such as arithmetic,
  current date, CSV lookup, or weather.
- Unsupported knowledge requirements must be explicitly flagged.
- A partially unsupported system can still proceed, but the generated
  agent must refuse unsupported requests.
"""


def check_groundability(
    brief,
    requirements,
    documents
):

    docs = document_summary(documents)

    prompt = f"""
ORIGINAL BRIEF:
{brief}

STRUCTURED REQUIREMENTS:
{requirements}

DOCUMENT EVIDENCE:
{docs}

Assess groundability.

Set groundable=true only when the core purpose is substantially
supported.

List every important unsupported requirement explicitly.
"""

    result = call_llm_json(
        GROUNDABILITY_SYSTEM,
        prompt,
        temperature=0
    )

    score = result.get("coverage_score", 0)

    try:
        score = int(score)
    except (ValueError, TypeError):
        score = 0

    result["coverage_score"] = max(
        0,
        min(100, score)
    )

    return result