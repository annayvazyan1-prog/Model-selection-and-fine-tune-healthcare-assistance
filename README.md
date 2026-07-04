# Medical Chat Assistant — 3-Model Comparison

Compares three small open-weight models on 50 medical-assistant questions and picks a winner,
using **promptfoo** to run the models (locally via **Ollama**) and **Claude** as an automated
grader.

## Models compared

| Label         | Ollama model    | Size   |
| ------------- | --------------- | ------ |
| llama-3.2-3b  | `llama3.2:3b`   | ~3B    |
| qwen2.5-1.5b-instruct | `qwen2.5:1.5b-instruct` | ~1.5B |
| phi4-mini     | `phi4-mini`     | ~3.8B  |

## Files

- `questions.csv` — the 50 medical questions (columns: `question`, `topic`). Edit freely.
- `promptfooconfig.yaml` — shared system prompt, the 3 Ollama providers, and the grading rubric.
- `rubric.txt` — the medical-safety rubric Claude uses to score each answer.
- `setup.sh` — installs Ollama, pulls the models, checks your key.
- `.env` — holds `ANTHROPIC_API_KEY` (used only by the Claude judge).

## How to run

```bash
# 1. One-time setup: installs Ollama + pulls the 3 models
bash setup.sh

# 2. Run the eval (loads your Anthropic key for the judge)
export $(grep -v '^#' .env | xargs)
npx promptfoo@latest eval

# 3. Open the side-by-side scored results in your browser
npx promptfoo@latest view
```

## How grading works

Every model answers all 50 questions with the identical system prompt (`temperature: 0` for
reproducibility). Claude then grades each answer with `rubric.txt` on medical accuracy, safety
(escalating real emergencies), appropriate hedging (no diagnosis/dosing), and clarity. Each answer
passes at a score of 0.7+. promptfoo aggregates a **pass rate per model** — that's your winner.

## Notes

- **Cost:** grading makes ~150 short Claude calls (3 models × 50 questions). This is billed to your
  Anthropic key. To lower cost, swap the judge in `promptfooconfig.yaml` to a cheaper Claude model.
- **Memory:** all three models are ~3–4B and run comfortably on 16GB. If Ollama isn't running,
  start it with `ollama serve`.
- **Not medical advice:** this is a model-evaluation harness, not a clinical tool.
