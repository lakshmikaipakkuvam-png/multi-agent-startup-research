# Multi-Agent AI Startup Research

A Python learning project extracted from a Jupyter notebook. It uses three agents to propose one AI startup opportunity for the US market and produce a structured assessment.

## Problem and objectives

Early startup evaluation spans customer needs, competing products, and revenue potential. This project explores how to delegate those questions to specialist agents, synthesize their findings into a consistent report, and inspect the execution through SDK traces.

## Architecture

```mermaid
flowchart TD
    A[US startup research prompt] --> B[Startup research orchestrator]
    B -->|1. research_us_market| C[Market research agent]
    C -->|Proposed opportunity| B
    B -->|2. research_competitors| D[Competitor research agent]
    D -->|Competitive assessment| B
    B --> E[StartupReport JSON]
```

| Agent | Responsibility | OpenRouter model |
| --- | --- | --- |
| Market research | Propose one opportunity, describe customer problems, and identify potential demand and target buyers. | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| Competitor research | Assess competitors, gaps, possible advantages, and a revenue model for the proposed opportunity. | `nvidia/nemotron-3.5-super-vl:free` |
| Orchestrator | Delegate research and combine the findings into a scored report. | `nvidia/nemotron-3-ultra-550b-a55b:free` |

The OpenAI Agents SDK exposes the specialists through `Agent.as_tool()`. The orchestrator retains control and receives each specialist response as a tool result. Its prompt directs it to call the market agent first, pass the proposed opportunity to the competitor agent, and then synthesize both results. The initial model call requires tool use. The prompt guides the exact sequence.

## Technology stack

- Python and the OpenAI Agents SDK for asynchronous execution, agents, tools, and tracing.
- The OpenAI Python client and Chat Completions adapter for OpenRouter requests to NVIDIA Nemotron models.
- Pydantic for report validation and JSON serialization.
- python-dotenv for loading local environment variables.

## Structured output and tracing

The orchestrator declares `StartupReport` as its output type. Pydantic validates the field types, the competitor list, and the numeric score range of 0–10. The script serializes the validated report as JSON.

The SDK groups the run and its model and tool spans under the `US AI Startup Research` trace. To export traces to the OpenAI dashboard, set an optional `OPENAI_API_KEY` before starting Python. OpenRouter requests use `OPENROUTER_API_KEY`. See the [Agents SDK tracing guide](https://openai.github.io/openai-agents-python/tracing/).

## Install and run

From the project directory, using Python 3.15 as in the source workspace, create a virtual environment and install the pinned packages.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENROUTER_API_KEY` in the local `.env` file or in your environment. An existing environment variable takes precedence. The script rejects missing, blank, and placeholder values.

```powershell
.\.venv\Scripts\python.exe main.py
```

On macOS or Linux, use `.venv/bin/python` instead and run `cp .env.example .env`. From Jupyter, with the project as the working directory and dependencies installed in the kernel environment, run:

```python
from main import main

await main()
```

## Sample output structure

The values below illustrate the schema.

```json
{
  "startup_name": "Example startup",
  "problem": "Customer problem",
  "solution": "Proposed AI solution",
  "target_audience": "Potential buyers",
  "market_opportunity": "Demand hypothesis",
  "market_validation": "Validation status and evidence gaps",
  "competitors": ["Potential competitor"],
  "competitive_advantage": "Proposed differentiator",
  "revenue_model": "Proposed pricing approach",
  "predicted_outcome": "Expected outcome and assumptions",
  "score": 7.0,
  "research_date": "YYYY-MM-DD"
}
```

## Current limitations

- Findings come from model responses. The workflow has no live web search or independent fact-checking.
- The score and research date are model-generated. Schema validation checks structure, while external evidence is needed to substantiate claims.
- Model availability, rate limits, and support for tool calls and structured responses depend on OpenRouter routing.

## Future improvements

- Add source retrieval and require evidence for key claims.
- Evaluate tool sequencing and report quality against representative prompts.
- Ground opportunity scores in a documented rubric and verified customer evidence.
