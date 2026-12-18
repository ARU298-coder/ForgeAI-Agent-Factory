import json
from pathlib import Path

from forgeai.documents import (
    load_documents,
    build_chunks,
)
from forgeai.intake import generate_requirements
from forgeai.groundability import check_groundability
from forgeai.generator import generate_agent_definition
from forgeai.eval_generator import generate_eval_set
from forgeai.runner import GeneratedAgent
from forgeai.judge import (
    run_evaluation,
    evaluation_summary,
)
from forgeai.critic import analyze_failures
from forgeai.optimizer import optimize_agent
from forgeai.report import (
    create_run_directory,
    save_json,
    build_final_report,
)
from forgeai.config import MAX_OPTIMIZATION_ITERATIONS


def run_factory(
    brief,
    document_paths,
    clarifying_answers=None,
    progress_callback=None,
):
    """
    Complete ForgeAI pipeline.

    brief + documents
        -> requirements
        -> groundability
        -> agent definition
        -> generated eval set
        -> evaluation
        -> critic
        -> targeted optimization
        -> final report
    """

    def progress(message):
        print(message)

        if progress_callback:
            progress_callback(message)

    if not brief or not brief.strip():
        raise ValueError(
            "Please provide an agent brief."
        )

    if not document_paths:
        raise ValueError(
            "Please upload at least one document."
        )

    # ---------------------------------------
    # 1. Load documents
    # ---------------------------------------

    progress("1/7 Loading documents...")

    documents = load_documents(
        document_paths
    )

    # ---------------------------------------
    # 2. Intake interviewer
    # ---------------------------------------

    progress(
        "2/7 Generating structured requirements..."
    )

    requirements = generate_requirements(
        brief=brief,
        documents=documents,
        answers=clarifying_answers,
    )

    # ---------------------------------------
    # 3. Groundability guard
    # ---------------------------------------

    progress(
        "3/7 Checking document groundability..."
    )

    groundability = check_groundability(
        brief=brief,
        requirements=requirements,
        documents=documents,
    )

    # ---------------------------------------
    # 4. Agent generator
    # ---------------------------------------

    progress(
        "4/7 Generating agent definition..."
    )

    agent_definition = (
        generate_agent_definition(
            brief=brief,
            requirements=requirements,
            groundability=groundability,
        )
    )

    # IMPORTANT:
    # Build chunks using parameters selected
    # by the generated agent definition.
    retrieval_config = (
        agent_definition.get(
            "retrieval",
            {}
        )
    )

    chunks = build_chunks(
        documents,
        chunk_size=retrieval_config.get(
            "chunk_size",
            900,
        ),
        overlap=retrieval_config.get(
            "chunk_overlap",
            150,
        ),
    )

    # ---------------------------------------
    # Create run directory
    # ---------------------------------------

    run_directory = create_run_directory(
        agent_definition.get(
            "name",
            "forge_agent",
        )
    )

    save_json(
        run_directory
        / "requirements.json",
        requirements,
    )

    save_json(
        run_directory
        / "groundability.json",
        groundability,
    )

    save_json(
        run_directory
        / "agent_definition_initial.json",
        agent_definition,
    )

    # ---------------------------------------
    # 5. Generate evaluations
    # ---------------------------------------

    progress(
        "5/7 Generating 20+ evaluation cases..."
    )

    eval_set = generate_eval_set(
        brief=brief,
        requirements=requirements,
        documents=documents,
    )

    save_json(
        run_directory
        / "eval_set.json",
        eval_set,
    )

    # ---------------------------------------
    # 6. Evaluate + optimize
    # ---------------------------------------

    progress(
        "6/7 Evaluating and optimizing agent..."
    )

    iterations = []
    current_definition = agent_definition
    previous_score = None
    pending_changes = [
        "Initial generated agent"
    ]

    for iteration_number in range(
        1,
        MAX_OPTIMIZATION_ITERATIONS + 1,
    ):

        progress(
            f"Running evaluation iteration "
            f"{iteration_number}/"
            f"{MAX_OPTIMIZATION_ITERATIONS}..."
        )

        # Rebuild chunks if optimizer changed
        # chunking configuration.
        retrieval_config = (
            current_definition.get(
                "retrieval",
                {}
            )
        )

        chunks = build_chunks(
            documents,
            chunk_size=retrieval_config.get(
                "chunk_size",
                900,
            ),
            overlap=retrieval_config.get(
                "chunk_overlap",
                150,
            ),
        )

        agent = GeneratedAgent(
            definition=current_definition,
            chunks=chunks,
        )

        results = run_evaluation(
            agent,
            eval_set,
        )

        summary = evaluation_summary(
            results
        )

        iteration_record = {
            "iteration":
                iteration_number,

            "agent_definition":
                current_definition,

            "summary":
                summary,

            "changes":
                pending_changes,

            "results":
                results,
        }

        iterations.append(
            iteration_record
        )

        save_json(
            run_directory
            / (
                f"iteration_"
                f"{iteration_number}.json"
            ),
            iteration_record,
        )

        progress(
            f"Iteration {iteration_number}: "
            f"{summary['score']}% "
            f"({summary['passed']}/"
            f"{summary['total']} passed)"
        )

        # Stop if all cases pass.
        if (
            summary["passed"]
            == summary["total"]
        ):
            progress(
                "All evaluation cases passed."
            )
            break

        # No optimization after final iteration.
        if (
            iteration_number
            >= MAX_OPTIMIZATION_ITERATIONS
        ):
            break

        # Critic diagnoses failures.
        critique = analyze_failures(
            current_definition,
            results,
        )

        save_json(
            run_directory
            / (
                f"critique_"
                f"{iteration_number}.json"
            ),
            critique,
        )

        if (
            critique.get(
                "dominant_failure"
            )
            == "none"
        ):
            progress(
                "Critic found no actionable "
                "remaining defect."
            )
            break

        # Apply targeted fix.
        optimized_definition, changes = (
            optimize_agent(
                current_definition,
                critique,
            )
        )

        if not changes:
            progress(
                "Optimizer proposed no "
                "effective configuration changes."
            )
            break

        # Optional early stop if score has
        # stopped improving significantly.
        if (
            previous_score is not None
            and summary["score"]
            < previous_score - 10
        ):
            progress(
                "Large score regression detected; "
                "continuing cautiously with "
                "targeted optimization."
            )

        previous_score = summary["score"]

        current_definition = (
            optimized_definition
        )

        pending_changes = changes

    # ---------------------------------------
    # 7. Honest final report
    # ---------------------------------------

    progress(
        "7/7 Creating final quality report..."
    )

    save_json(
        run_directory
        / "agent_definition_final.json",
        current_definition,
    )

    report = build_final_report(
        brief=brief,
        requirements=requirements,
        groundability=groundability,
        final_definition=current_definition,
        iterations=iterations,
    )

    save_json(
        run_directory
        / "final_report.json",
        report,
    )

    progress(
        "ForgeAI run completed successfully."
    )

    return {
        "run_directory":
            str(run_directory),

        "requirements":
            requirements,

        "groundability":
            groundability,

        "agent_definition":
            current_definition,

        "eval_set":
            eval_set,

        "iterations":
            iterations,

        "report":
            report,

        "documents":
            documents,

        "chunks":
            chunks,
    }