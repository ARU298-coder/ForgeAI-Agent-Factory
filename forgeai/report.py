import json
from datetime import datetime
from pathlib import Path

from forgeai.config import OUTPUT_DIR


def save_json(path, data):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


def create_run_directory(
    agent_name="forge_agent"
):
    safe_name = "".join(
        character
        if character.isalnum()
        else "_"
        for character in agent_name
    ).strip("_")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = (
        OUTPUT_DIR
        / f"{safe_name}_{timestamp}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return run_dir


def build_final_report(
    brief,
    requirements,
    groundability,
    final_definition,
    iterations
):
    if iterations:
        final_iteration = iterations[-1]

        final_score = final_iteration[
            "summary"
        ]["score"]

        remaining_failures = []

        for result in final_iteration[
            "results"
        ]:
            if (
                result["judgment"].get(
                    "score",
                    0
                )
                < 75
            ):
                remaining_failures.append({
                    "id":
                        result["case"].get(
                            "id"
                        ),
                    "question":
                        result["case"].get(
                            "question"
                        ),
                    "category":
                        result[
                            "judgment"
                        ].get(
                            "failure_category"
                        ),
                    "reason":
                        result[
                            "judgment"
                        ].get(
                            "explanation"
                        )
                })

    else:
        final_score = 0
        remaining_failures = []

    scorecard = []

    for iteration in iterations:

        scorecard.append({
            "iteration":
                iteration["iteration"],
            "score":
                iteration["summary"][
                    "score"
                ],
            "passed":
                iteration["summary"][
                    "passed"
                ],
            "failed":
                iteration["summary"][
                    "failed"
                ],
            "changes":
                iteration.get(
                    "changes",
                    []
                )
        })

    return {
        "brief": brief,
        "final_quality_score":
            final_score,
        "groundability":
            groundability,
        "scorecard":
            scorecard,
        "remaining_failures":
            remaining_failures,
        "final_agent_definition":
            final_definition,
        "honest_assessment":
            (
                "All generated evaluations passed "
                "the configured threshold."
                if not remaining_failures
                else
                f"{len(remaining_failures)} "
                "evaluation case(s) remain below "
                "the passing threshold. They are "
                "reported rather than hidden."
            )
    }