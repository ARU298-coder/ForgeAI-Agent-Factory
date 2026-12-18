import gradio as gr

from forgeai.pipeline import run_factory
from forgeai.documents import load_documents, build_chunks
from forgeai.runner import GeneratedAgent


# ============================================================
# GLOBAL STATE
# ============================================================

CURRENT_AGENT = None


# ============================================================
# HELPERS
# ============================================================

def normalize_files(files):
    """
    Convert Gradio uploaded files into normal file paths.
    """

    if not files:
        return []

    paths = []

    for file in files:
        if isinstance(file, str):
            paths.append(file)

        elif hasattr(file, "name"):
            paths.append(file.name)

        else:
            paths.append(str(file))

    return paths


# ============================================================
# BUILD AGENT
# ============================================================

def build_agent(brief, files):
    """
    Run the complete ForgeAI factory.
    """

    global CURRENT_AGENT

    if not brief or not brief.strip():
        return (
            "## ❌ Please enter an agent brief.",
            {},
            {},
            {},
            {},
        )

    paths = normalize_files(files)

    if not paths:
        return (
            "## ❌ Please upload at least one document.",
            {},
            {},
            {},
            {},
        )

    try:
        # ----------------------------------------------------
        # Run full ForgeAI pipeline
        # ----------------------------------------------------

        result = run_factory(
            brief=brief.strip(),
            document_paths=paths,
        )

        definition = result["agent_definition"]

        retrieval_config = definition.get(
            "retrieval",
            {},
        )

        # ----------------------------------------------------
        # Rebuild final optimized agent
        # ----------------------------------------------------

        documents = load_documents(paths)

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

        CURRENT_AGENT = GeneratedAgent(
            definition=definition,
            chunks=chunks,
        )

        # ----------------------------------------------------
        # Extract final results
        # ----------------------------------------------------

        report = result["report"]

        final_score = report.get(
            "final_quality_score",
            0,
        )

        groundability_score = (
            result["groundability"].get(
                "coverage_score",
                0,
            )
        )

        iterations = result.get(
            "iterations",
            [],
        )

        if iterations:
            final_summary = iterations[-1].get(
                "summary",
                {},
            )
        else:
            final_summary = {}

        passed = final_summary.get(
            "passed",
            0,
        )

        failed = final_summary.get(
            "failed",
            0,
        )

        total = final_summary.get(
            "total",
            0,
        )

        selected_tools = definition.get(
            "tools",
            [],
        )

        if selected_tools:
            tools_text = ", ".join(
                selected_tools
            )
        else:
            tools_text = (
                "No external tools selected"
            )

        # ----------------------------------------------------
        # Status display
        # ----------------------------------------------------

        status = f"""
# ✅ ForgeAI Build Complete

### 🤖 {definition.get("name", "Generated Agent")}

**Groundability Score:** {groundability_score}%

**Final Quality Score:** {final_score}%

**Evaluation Passed:** {passed}/{total}

**Remaining Failures:** {failed}

**Optimization Iterations:** {len(iterations)}

**Selected Tools:** {tools_text}

**Artifacts Saved At:**

`{result["run_directory"]}`
"""

        remaining_failures = report.get(
            "remaining_failures",
            [],
        )

        if remaining_failures:
            status += f"""

### ⚠️ Honest Quality Report

{len(remaining_failures)} evaluation case(s)
remain below the passing threshold.

ForgeAI reports these failures rather than
claiming an artificial 100% score.
"""

        else:
            status += """

### 🎯 Evaluation Result

All generated evaluation cases passed the
configured quality threshold.
"""

        return (
            status,
            result["requirements"],
            result["groundability"],
            definition,
            report,
        )

    except Exception as error:
        CURRENT_AGENT = None

        print(
            "FORGEAI BUILD ERROR:",
            repr(error),
        )

        return (
            f"""
# ❌ ForgeAI Build Failed

**Error type:** {type(error).__name__}

**Message:** `{str(error)}`

Check the VS Code terminal for additional details.
""",
            {},
            {},
            {},
            {},
        )


# ============================================================
# CHAT WITH GENERATED AGENT
# ============================================================

def chat_with_agent(message, history):
    """
    Chat with the latest successfully generated agent.
    """

    global CURRENT_AGENT

    if CURRENT_AGENT is None:
        return (
            "No generated agent is loaded yet. "
            "Go to the Agent Factory tab, upload "
            "documents and build an agent first."
        )

    if not message:
        return "Please enter a question."

    if not message.strip():
        return "Please enter a question."

    try:
        result = CURRENT_AGENT.answer(
            message.strip()
        )

        return result["answer"]

    except Exception as error:
        print(
            "CHAT ERROR:",
            repr(error),
        )

        return (
            f"Agent error: "
            f"{type(error).__name__}: "
            f"{str(error)}"
        )


# ============================================================
# GRADIO USER INTERFACE
# ============================================================

with gr.Blocks(
    title="ForgeAI"
) as demo:

    gr.Markdown(
        """
# 🔨 ForgeAI

## The Agent That Builds Agents

Give ForgeAI a short agent brief and a collection
of knowledge documents.

ForgeAI automatically performs:

**Requirements → Groundability → Agent Generation →
Retrieval → Auto-Evaluation → Judge → Critic →
Optimization → Final Quality Report**
"""
    )

    # ========================================================
    # TAB 1 - AGENT FACTORY
    # ========================================================

    with gr.Tab("🏭 Agent Factory"):

        gr.Markdown(
            """
### Step 1 — Describe the agent

Explain what kind of assistant you want ForgeAI
to create.
"""
        )

        brief_input = gr.Textbox(
            label="Agent Brief",
            placeholder=(
                "Example: I need an assistant that "
                "answers HR policy questions for shore "
                "staff using the supplied HR documents."
            ),
            lines=5,
        )

        gr.Markdown(
            """
### Step 2 — Upload knowledge documents

Supported formats:

**PDF · CSV · TXT · Markdown**
"""
        )

        document_input = gr.File(
            label="Knowledge Documents",
            file_count="multiple",
            file_types=[
                ".pdf",
                ".csv",
                ".txt",
                ".md",
            ],
        )

        build_button = gr.Button(
            "🔨 Build, Test & Optimize Agent",
            variant="primary",
        )

        gr.Markdown("---")

        status_output = gr.Markdown(
            """
### Ready

Enter a brief and upload documents to begin.
"""
        )

        with gr.Accordion(
            "📋 Structured Requirements",
            open=False,
        ):
            requirements_output = gr.JSON(
                label="Requirements"
            )

        with gr.Accordion(
            "🛡️ Groundability Report",
            open=False,
        ):
            groundability_output = gr.JSON(
                label="Groundability"
            )

        with gr.Accordion(
            "🤖 Generated Agent Definition",
            open=False,
        ):
            definition_output = gr.JSON(
                label="Agent Definition"
            )

        with gr.Accordion(
            "📊 Final Quality Report",
            open=True,
        ):
            report_output = gr.JSON(
                label="Quality Report"
            )

        build_button.click(
            fn=build_agent,
            inputs=[
                brief_input,
                document_input,
            ],
            outputs=[
                status_output,
                requirements_output,
                groundability_output,
                definition_output,
                report_output,
            ],
        )

    # ========================================================
    # TAB 2 - TEST GENERATED AGENT
    # ========================================================

    with gr.Tab(
        "💬 Test Generated Agent"
    ):

        gr.Markdown(
            """
## Test the Generated Agent

First build an agent from the **Agent Factory**
tab.

After ForgeAI completes its evaluation and
optimization loop, test the final agent here.

The generated agent should answer supported
questions from the uploaded documents and refuse
unsupported questions.
"""
        )

        chatbot = gr.Chatbot()

        message_input = gr.Textbox(
            label="Your Question",
            placeholder=(
                "Ask the generated agent a question..."
            ),
        )

        send_button = gr.Button(
            "Send",
            variant="primary",
        )

        clear_button = gr.Button(
            "Clear Chat"
        )

        def respond(message, chat_history):
            """
            Manual chatbot implementation to avoid
            ChatInterface version compatibility issues.
            """

            if chat_history is None:
                chat_history = []

            answer = chat_with_agent(
                message,
                chat_history,
            )

            # Gradio 6 Chatbot expects message dictionaries.
            chat_history = list(chat_history)

            chat_history.append(
                {
                    "role": "user",
                    "content": message,
                }
            )

            chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

            return "", chat_history

        send_button.click(
            fn=respond,
            inputs=[
                message_input,
                chatbot,
            ],
            outputs=[
                message_input,
                chatbot,
            ],
        )

        message_input.submit(
            fn=respond,
            inputs=[
                message_input,
                chatbot,
            ],
            outputs=[
                message_input,
                chatbot,
            ],
        )

        clear_button.click(
            fn=lambda: [],
            inputs=[],
            outputs=chatbot,
        )

    # ========================================================
    # TAB 3 - ABOUT
    # ========================================================

    with gr.Tab("ℹ️ About"):

        gr.Markdown(
            """
# About ForgeAI

ForgeAI is an automated **AI-agent factory**.

It does not simply answer questions itself.
Instead, it takes an unseen brief and document
collection and builds a new agent.

### ForgeAI produces

- Structured requirements
- Groundability analysis
- Generated system prompt
- Retrieval configuration
- Tool selection
- Output contract
- 20+ automatically generated evaluations
- Per-case evaluation results
- Failure classifications
- Critic recommendations
- Targeted optimization changes
- Iteration scorecards
- Final agent definition
- Honest quality report

### Retrieval

The lightweight retrieval layer uses:

**TF-IDF → Cosine Similarity → Top-K Chunks**

### Evaluation

Failures are classified into:

- Retrieval miss
- Prompt defect
- Hallucination
- Wrong refusal

ForgeAI then applies targeted fixes and
re-evaluates the agent for a maximum of three
iterations.
"""
        )


# ============================================================
# START FORGEAI
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 55)
    print("FORGEAI - THE AGENT THAT BUILDS AGENTS")
    print("=" * 55)
    print("Starting ForgeAI...")
    print("Open: http://127.0.0.1:7860")
    print("=" * 55)
    print()

    demo.queue()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )