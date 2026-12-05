# PM Scenario Trainer

A local game built from a 224-question PMP-style scenario bank (People,
Process, Business Environment, Tools & Techniques, Risk, Finance, Diagnose,
Plan & Align, Execute & Adapt, Deliver & Sustain). Two ways to play:

1. **Quiz Mode** — pick one of 4 options. Scored instantly and
   deterministically (no LLM call) — this is just answer-key lookup — and
   shows the rationale, underlying concept, PMBOK reference, and exam tip.
2. **Open-Response Mode** — type or speak a free-form answer to the same
   scenario. Your local Ollama model grades it against the *actual*
   best-practice answer and rationale for that scenario (not a generic
   rubric), across 4 dimensions: correctness, reasoning/concept,
   completeness, communication.

No RAG, no vector DB, no embeddings — the question bank is just a JSON file
injected directly into the grading prompt. That's all this size/shape of
content needs.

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
  - `POST /api/score` — `{scenario_id, response_text}` → calls your local
    Ollama with a prompt grounded in that scenario's real correct answer and
    rationale, returns per-dimension scores (1-5) + strengths/improvements.
- **`templates/index.html`** — single page, no build step. Category filter,
  scenario picker, a Quiz/Open-Response mode toggle, and voice input via the
  browser's built-in Web Speech API (Chrome/Edge) — no separate speech model
  to run locally.

## Setup

1. Make sure Ollama is running and has a model pulled (only needed for Open-
   Response Mode — Quiz Mode works with no Ollama at all):
   ```bash
   ollama pull llama3.1
   ollama serve   # if not already running as a service
   ```

2. Install Python deps (ideally in a venv):
   ```bash
   cd pm-game
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   python app.py
   ```
   or
   ```bash
   uvicorn app:app --reload
   ```

4. Open http://localhost:8000

## Configuration

Environment variables (optional):
- `OLLAMA_HOST` — default `http://localhost:11434`
- `OLLAMA_MODEL` — default `llama3.1` (use whatever you've pulled, e.g. `qwen2.5:14b`, `mistral`)

## Notes on grading quality (Open-Response Mode)

- Smaller local models (7-8B) will give usable but sometimes inconsistent
  scores. 14B+ models (or `llama3.1:70b` if you have the hardware) grade
  more reliably.
- The prompt asks for strict JSON (`"format": "json"` in the Ollama request)
  and the backend has a fallback regex extractor in case a model wraps the
  JSON in commentary or code fences.
- Grading is grounded in the scenario's real `correct_answer` / `why` /
  `concept` fields, so it's judging "does this response align with the
  known-correct approach and reasoning," not vibes against a vague rubric.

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
