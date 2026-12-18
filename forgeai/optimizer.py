import copy

from forgeai.generator import (
    validate_agent_definition
)


def optimize_agent(
    definition,
    critique
):
    """
    Apply targeted changes without regenerating
    the entire agent.
    """

    updated = copy.deepcopy(
        definition
    )

    changes_made = []

    recommended = critique.get(
        "recommended_changes",
        {}
    )

    # ---------------------------------
    # Retrieval fixes
    # ---------------------------------

    retrieval_changes = recommended.get(
        "retrieval",
        {}
    )

    retrieval = updated.setdefault(
        "retrieval",
        {}
    )

    for key in [
        "top_k",
        "chunk_size",
        "chunk_overlap"
    ]:
        if key in retrieval_changes:

            old_value = retrieval.get(key)

            new_value = retrieval_changes[key]

            retrieval[key] = new_value

            changes_made.append(
                f"retrieval.{key}: "
                f"{old_value} -> {new_value}"
            )

    # ---------------------------------
    # Prompt fixes
    # ---------------------------------

    additions = recommended.get(
        "system_prompt_additions",
        []
    )

    if additions:

        current_prompt = updated.get(
            "system_prompt",
            ""
        )

        for addition in additions:

            if addition not in current_prompt:

                current_prompt += (
                    "\n\n"
                    + str(addition).strip()
                )

                changes_made.append(
                    "Added system prompt rule: "
                    + str(addition)
                )

        updated["system_prompt"] = (
            current_prompt.strip()
        )

    # ---------------------------------
    # Output contract fixes
    # ---------------------------------

    contract_changes = recommended.get(
        "output_contract_changes",
        {}
    )

    contract = updated.setdefault(
        "output_contract",
        {}
    )

    for key, value in (
        contract_changes.items()
    ):

        old_value = contract.get(key)

        contract[key] = value

        changes_made.append(
            f"output_contract.{key}: "
            f"{old_value} -> {value}"
        )

    updated = validate_agent_definition(
        updated
    )

    return updated, changes_made