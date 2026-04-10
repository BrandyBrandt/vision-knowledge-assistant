# Vision Knowledge Assistant - Local Edition

This folder is the local-only edition of the project, prepared as a clean GitHub-friendly version that runs without Azure credentials.

It keeps:
- the ophthalmology dataset,
- the local retrieval pipeline,
- local grounded answers,
- routing and verification,
- the Streamlit demo,
- the LangGraph local workflow option.

It does not require:
- Azure OpenAI,
- Azure AI Search,
- API keys,
- a `.env` file.

## What It Does

The assistant can answer questions about:
- glaucoma,
- cataracts,
- dry eye,
- age-related macular degeneration,
- diabetic eye disease,
- ophthalmic device recalls and safety evidence,
- ophthalmology clinical-trial summaries.

It uses retrieved source chunks, cites them in the answer, and verifies whether the answer stayed grounded in the retrieved evidence.

## Architecture

Main pipeline:
1. Collect public ophthalmology data from `NEI`, `ClinicalTrials.gov`, and `openFDA`.
2. Normalize the data into a common document format.
3. Split documents into section-aware chunks.
4. Retrieve the best chunks for a user query.
5. Route the query to the appropriate answer path.
6. Generate a grounded local answer.
7. Verify citations and route alignment.

Implemented components:
- hybrid local retrieval in `src/retrieval.py`
- router and verifier logic in `src/qa_engine.py`
- optional LangGraph workflow in `src/agent_graph.py`
- Streamlit demo UI in `src/app.py`

## Data Sources

The dataset is built from public, reputable sources:
- National Eye Institute
- ClinicalTrials.gov
- openFDA

Key files:
- `data/source_catalog.json`
- `data/processed/documents.jsonl`
- `data/processed/chunks.jsonl`

## Local Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the demo:

```powershell
streamlit run .\src\app.py
```

Run a CLI query:

```powershell
python .\src\qa_cli.py "How is wet AMD treated?"
```

Run the local flow through LangGraph:

```powershell
python .\src\qa_cli.py "How is wet AMD treated?" --engine langgraph
```

## Evaluation

The repo includes a reusable evaluation set in `data/evaluation_set.json`.

Examples:

```powershell
python .\scripts\evaluate_answers.py local
```

Evaluation reports are generated locally and ignored by Git.

## GitHub Notes

This local edition is the best version to publish directly to GitHub because it works without cloud credentials.

Someone cloning the repo can:
- install dependencies,
- run the local retrieval and local answer mode,
- inspect the dataset and code,
- use the app immediately.

## Demo Assets

Example screenshots are stored in `results/`.

For the strongest presentation, pair this repo with a separate PDF deck or screenshots from the full Azure edition.

## Why This Project Is Strong

This prototype demonstrates:
- Python engineering,
- applied RAG,
- agentic workflow design,
- retrieval evaluation,
- medical-domain grounding,
- explainability through citations and source inspection.
