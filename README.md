# ForgeAI — The Agent That Builds Agents

ForgeAI is an autonomous GenAI agent factory that converts a natural-language brief and a set of documents into a working, evaluated and iteratively optimized AI agent.

## Pipeline

Brief + Documents
→ Intake Interviewer
→ Groundability Guard
→ Agent Generator
→ Retrieval Configuration
→ Tool Selection
→ Auto Eval Generator
→ Generated Agent
→ Hybrid Judge
→ Failure Classification
→ Critic
→ Targeted Optimizer
→ Re-evaluation
→ Final Agent + Honest Quality Report

## Core Features

- Structured requirements generation
- Maximum 5 clarifying questions
- Groundability checking
- Automatic system-prompt generation
- Dynamic retrieval configuration
- Selective tool attachment
- PDF, CSV, TXT and Markdown ingestion
- TF-IDF + cosine-similarity retrieval
- 20 automatically generated evaluation cases
- Batched LLM evaluation for API efficiency
- Grounding and correctness evaluation
- Refusal testing
- Failure classification:
  - retrieval miss
  - prompt defect
  - hallucination
  - wrong refusal
- Targeted optimization
- Maximum 3 optimization iterations
- Per-iteration scorecards
- Honest final quality report
- Generic generated-agent chat runner
- Gradio web interface

## Tool Registry

ForgeAI can selectively attach:

- CSV lookup
- Calculator
- Current date
- Open-Meteo weather API

Tools are selected according to the generated agent's requirements.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt