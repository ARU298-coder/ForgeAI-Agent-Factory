import json

from forgeai.llm import call_llm, call_llm_json
from forgeai.retrieval import TfidfRetriever


BATCH_AGENT_SYSTEM = """
You are a generated document-grounded AI agent.

You will receive multiple independent questions.

For EACH question:
- Use ONLY its supplied retrieved evidence.
- Never use outside factual knowledge.
- Never invent missing details.
- If evidence is insufficient, refuse according to the supplied
  refusal instruction.
- Cite only source filenames contained in that question's evidence.

Return ONLY a valid JSON array:

[
  {
    "id": "E001",
    "answer": "answer text"
  }
]

Return exactly one answer for every supplied ID.
"""


class GeneratedAgent:

    def __init__(
        self,
        definition,
        chunks,
    ):
        self.definition = definition
        self.chunks = chunks
        self.retriever = TfidfRetriever(
            chunks
        )

    def retrieve(self, question):

        retrieval_config = (
            self.definition.get(
                "retrieval",
                {}
            )
        )

        top_k = retrieval_config.get(
            "top_k",
            4,
        )

        context, retrieved = (
            self.retriever.build_context(
                question,
                top_k=top_k,
            )
        )

        return context, retrieved

    def answer(self, question):
        """
        Normal single-question mode used by
        the interactive chat UI.
        """

        context, retrieved = self.retrieve(
            question
        )

        system_prompt = self.definition.get(
            "system_prompt",
            "",
        )

        output_contract = (
            self.definition.get(
                "output_contract",
                {}
            )
        )

        refusal = output_contract.get(
            "refusal_message",
            "I cannot answer that from "
            "the available documents.",
        )

        best_score = (
            retrieved[0].get(
                "score",
                0,
            )
            if retrieved
            else 0
        )

        prompt = f"""
QUESTION:
{question}

RETRIEVED DOCUMENT EVIDENCE:
{context}

BEST RETRIEVAL SCORE:
{best_score}

RULES:

1. Use ONLY the retrieved evidence.
2. Never use outside factual knowledge.
3. Never invent missing information.
4. If evidence is insufficient, respond with:
   "{refusal}"
5. When answering from evidence, end with:
   Sources: <source filenames>
6. Cite only sources present in the evidence.
"""

        answer = call_llm(
            system_prompt,
            prompt,
            temperature=0.05,
            max_tokens=1200,
        )

        return {
            "question":
                question,

            "answer":
                answer,

            "retrieved_chunks":
                retrieved,

            "best_retrieval_score":
                best_score,
        }

    def answer_batch(
        self,
        cases,
        batch_size=5,
    ):
        """
        Answer evaluation questions in batches.

        20 evaluation cases with batch_size=5
        requires approximately four LLM calls
        instead of twenty.
        """

        all_results = []

        output_contract = (
            self.definition.get(
                "output_contract",
                {}
            )
        )

        refusal = output_contract.get(
            "refusal_message",
            "I cannot answer that from "
            "the available documents.",
        )

        generated_system_prompt = (
            self.definition.get(
                "system_prompt",
                "",
            )
        )

        for start in range(
            0,
            len(cases),
            batch_size,
        ):
            batch = cases[
                start:start + batch_size
            ]

            prepared = []
            retrieval_map = {}

            for case in batch:

                case_id = case.get(
                    "id"
                )

                question = case.get(
                    "question",
                    "",
                )

                context, retrieved = (
                    self.retrieve(
                        question
                    )
                )

                retrieval_map[
                    case_id
                ] = retrieved

                prepared.append({
                    "id":
                        case_id,

                    "question":
                        question,

                    "retrieved_evidence":
                        context,

                    "refusal_instruction":
                        refusal,
                })

            prompt = f"""
GENERATED AGENT SYSTEM PROMPT:

{generated_system_prompt}


QUESTIONS AND THEIR INDEPENDENT
RETRIEVED EVIDENCE:

{json.dumps(prepared, indent=2)}

Answer every question independently.

IMPORTANT:
Evidence for one question must NEVER be used
to answer another question.

Return ONLY a JSON array containing:
id and answer.
"""

            response = call_llm_json(
                BATCH_AGENT_SYSTEM,
                prompt,
                temperature=0.05,
                max_tokens=5000,
            )

            if isinstance(
                response,
                dict,
            ):
                response = response.get(
                    "answers",
                    response.get(
                        "results",
                        [],
                    ),
                )

            if not isinstance(
                response,
                list,
            ):
                raise ValueError(
                    "Batch agent did not "
                    "return a JSON list."
                )

            answer_map = {
                item.get("id"):
                    item.get(
                        "answer",
                        "",
                    )
                for item in response
                if isinstance(
                    item,
                    dict,
                )
            }

            for case in batch:

                case_id = case.get(
                    "id"
                )

                retrieved = (
                    retrieval_map.get(
                        case_id,
                        [],
                    )
                )

                answer = (
                    answer_map.get(
                        case_id,
                        "",
                    )
                )

                if not answer:
                    answer = refusal

                best_score = (
                    retrieved[0].get(
                        "score",
                        0,
                    )
                    if retrieved
                    else 0
                )

                all_results.append({
                    "question":
                        case.get(
                            "question",
                            "",
                        ),

                    "answer":
                        answer,

                    "retrieved_chunks":
                        retrieved,

                    "best_retrieval_score":
                        best_score,
                })

            print(
                f"Answered evaluation batch "
                f"{start + 1}-"
                f"{min(start + batch_size, len(cases))}"
                f"/{len(cases)}"
            )

        return all_results