# PM Scenario Trainer

A local game built from a 224-question PMP-style scenario bank (People,
Process, Business Environment, Tools & Techniques, Risk, Finance, Diagnose,
Plan & Align, Execute & Adapt, Deliver & Sustain). Two ways to play:

1. **Quiz Mode** — pick one of 4 options. Scored instantly and
   deterministically (no LLM call) — this is just answer-key lookup — and
   shows the rationale, underlying concept, PMBOK reference, and exam tip.
2. **Open-Response Mode** — type or speak a free-form answer to the same
   scenario. An Azure OpenAI chat deployment grades it against the *actual*
   best-practice answer and rationale for that scenario (not a generic
   rubric), across 4 dimensions: correctness, reasoning/concept,
   completeness, communication.

No RAG, no vector DB, no embeddings — the question bank is just a JSON file
injected directly into the grading prompt. That's all this size/shape of
content needs.

> Originally built against a local Ollama model; now deployed via Azure AI
> Foundry + Azure OpenAI (see Setup below) so it can run without a local GPU.
> The Ollama path can be restored by swapping `call_azure_openai()` back for
> an `/api/generate` call if you want to run fully offline again.

## How it works

- **`scenarios.json`** — the transformed question bank (224 scenarios, 10
  categories). Each entry has the question, 4 options, the correct index,
  the rationale (`why`), the underlying PM `concept`, a PMBOK/Standard
  `reference`, and an `exam_tip`. Regenerate this from a refreshed source
  file at any time with `python build_scenarios.py` (edit the `SRC` path at
  the top of that script first).
- **`build_scenarios.py`** — one-off transform script that converts a raw
  question-bank JSON file (array of `{id, category, topic, question,
  options, correctAnswerIndex, correctAnswer, why, concept, reference,
  examTip}`) into `scenarios.json`. Re-run it if you get a new/bigger
  question file.
- **`app.py`** (FastAPI):
  - `GET /api/categories` — list of categories for the filter dropdown.
  - `GET /api/scenarios?category=...` — scenario list (id, category, topic,
    prompt, options) for the selected category, or all.
  - `POST /api/quiz/submit` — `{scenario_id, selected_index}` → instant
    correct/incorrect + rationale/concept/reference/exam tip. No LLM call.
  - `POST /api/score` — `{scenario_id, response_text}` → calls your Azure
    OpenAI deployment with a prompt grounded in that scenario's real correct
    answer and rationale, returns per-dimension scores (1-5) +
    strengths/improvements.
- **`templates/index.html`** — single page, no build step. Category filter,
  scenario picker, a Quiz/Open-Response mode toggle, and voice input via the
  browser's built-in Web Speech API (Chrome/Edge) — no separate speech model
  to run locally.

## Setup

1. Deploy a chat model in [Azure AI Foundry](https://ai.azure.com) (Model
   Catalog → pick a non-deprecated model, e.g. `gpt-5-mini` → Deploy). Note
   the deployment name, the project's Azure OpenAI endpoint, and an API key
   (all shown on the project/deployment pages). Quiz Mode works with none of
   this configured — only Open-Response Mode needs it.

2. Set these as environment variables before running the app:
   ```bash
   export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com"
   export AZURE_OPENAI_API_KEY="<your-key>"
   export AZURE_OPENAI_DEPLOYMENT="<your-deployment-name>"
   # Only if Azure's own "view code" sample for your deployment shows a
   # different api-version than the default below:
   export AZURE_OPENAI_API_VERSION="2024-10-21"
   ```

3. Install Python deps (ideally in a venv):
   ```bash
   cd pm-game
   pip install -r requirements.txt
   ```

4. Run the app:
   ```bash
   python app.py
   ```
   or
   ```bash
   uvicorn app:app --reload
   ```

5. Open http://localhost:8000

## Configuration

Environment variables:
- `AZURE_OPENAI_ENDPOINT` — e.g. `https://pm-scenario-trainer-resource.openai.azure.com`
- `AZURE_OPENAI_API_KEY` — from the Foundry project or deployment page
- `AZURE_OPENAI_DEPLOYMENT` — default `pm-trainer-chat`; set to whatever you named your deployment
- `AZURE_OPENAI_API_VERSION` — default `2024-10-21`; override if Azure's sample code for your model shows a different version string

If any of these are missing, `/api/score` returns a clear error explaining
what's unconfigured, rather than failing silently. Quiz Mode is unaffected
either way.

## Notes on grading quality (Open-Response Mode)

- `gpt-5-mini` (or similar current-generation "mini" models) handles the
  JSON-structured rubric grading reliably and supports native JSON mode
  (`response_format: {"type": "json_object"}`), which the backend requests.
- The backend still has a fallback regex extractor (`extract_json`) in case
  a model ever wraps its JSON in commentary or code fences.
- Grading is grounded in the scenario's real `correct_answer` / `why` /
  `concept` fields, so it's judging "does this response align with the
  known-correct approach and reasoning," not vibes against a vague rubric.
- Deployed models can be deprecated on a schedule (check the model's page in
  the Foundry catalog) — swap `AZURE_OPENAI_DEPLOYMENT` to a newer
  deployment when that approaches without any other code changes.

## Extending

- **Refresh/expand the question bank**: drop a new source JSON (same shape
  as the original upload) somewhere, point `SRC` in `build_scenarios.py` at
  it, and re-run the script. It fully regenerates `scenarios.json`.
- **Category-specific rubrics**: currently all scenarios share one 4-
  dimension rubric (`rubric_dimensions` in `scenarios.json`). Splitting by
  category is a small change to the JSON shape plus a lookup in
  `build_grading_prompt()`.
- **Persisting scores over time** (quiz streak, weak-category tracking): not
  included — would need a small SQLite file logging
  `(timestamp, scenario_id, mode, correct_or_score)` rows, and a stats view
  on the frontend.
- **Spaced repetition**: the bank already groups "K" items (shuffled-option
  repeats of the same concept) — could surface a missed concept's repeat
  question sooner.
