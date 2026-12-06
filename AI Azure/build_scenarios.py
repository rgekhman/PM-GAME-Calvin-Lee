"""
One-off transform: convert the uploaded PMP-style question bank
(6c7fc0e9-questions.json) into pm-game's scenarios.json schema.

Each source item already has everything the game needs:
  - a scenario/question prompt
  - 4 answer options with a correct index  -> powers Quiz Mode (instant, no LLM)
  - why / concept / reference / examTip    -> powers Open-Response grading
    (grounds the local LLM in the actual right answer instead of a
    generic rubric, so it can score free-typed/spoken answers against
    real PMBOK-based reasoning)
"""
import json

SRC = "/mnt/user-data/uploads/6c7fc0e9-questions.json"
OUT = "scenarios.json"

with open(SRC, encoding="utf-8-sig") as f:
    raw = json.load(f)

rubric_dimensions = [
    {
        "key": "correctness",
        "label": "Correctness",
        "description": "Does the response's recommended action match the best-practice answer for this scenario?",
    },
    {
        "key": "reasoning",
        "label": "Reasoning & concept",
        "description": "Does the response demonstrate the underlying PM concept/principle, not just the right-sounding words?",
    },
    {
        "key": "completeness",
        "label": "Completeness",
        "description": "Does the response address the key considerations (stakeholders, risk, governance, etc.) rather than a partial answer?",
    },
    {
        "key": "communication",
        "label": "Communication & structure",
        "description": "Is the response clear, concise, and organized?",
    },
]

scenarios = []
categories = set()
for item in raw:
    categories.add(item["category"])
    scenarios.append(
        {
            "id": item["id"],
            "category": item["category"],
            "topic": item["topic"],
            "title": item["topic"],
            "prompt": item["question"],
            "options": item["options"],
            "correct_answer_index": item["correctAnswerIndex"],
            "correct_answer": item["correctAnswer"],
            "why": item["why"],
            "concept": item["concept"],
            "reference": item["reference"],
            "exam_tip": item["examTip"],
        }
    )

out = {
    "rubric_dimensions": rubric_dimensions,
    "categories": sorted(categories),
    "scenarios": scenarios,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"Wrote {len(scenarios)} scenarios across {len(categories)} categories to {OUT}")
