# CallSynth AI: Synthetic Call Transcript Generator

Generates intent-labeled synthetic customer-support conversations (Python + LangChain + GPT), evaluates their
quality and diversity, and packages them into a dataset for intent-classification experiments.

Fictional company used for the demo: **NovaHome** (smart-home hub, camera, thermostat + NovaCare subscription).
**10 intents x 3 scenarios x 5 personas.** All entities (names, emails, order IDs) are made up.

## 1. Setup in VS Code

```bash
# open the callsynth-ai folder in VS Code, then open the terminal (Ctrl+`)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

For GPT generation: copy `.env.example` to `.env` and paste your OpenAI API key (`OPENAI_API_KEY=...`).
No key? Use `--mode mock` (offline, template-based) to test everything.

## 2. Run

```bash
python run_pipeline.py all --mode mock                      # full pipeline, offline test
python run_pipeline.py all --mode llm --per-intent 30       # real GPT-generated data (300 transcripts)
```

Or step by step (matches the 4 weekly milestones):

| Week | Command | Output |
|---|---|---|
| 1 Intent & scenario design | `python run_pipeline.py spec` | `docs/intent_specification.md` |
| 2 Generation pipeline | `python run_pipeline.py generate --mode llm --per-intent 30` | `data/raw/transcripts.jsonl` + generation log |
| 3 Quality & diversity | `python run_pipeline.py evaluate` | `data/reports/quality_report.md/.json` |
| 4 Final dataset | `python run_pipeline.py build` | `data/final/` (CSV, JSONL, splits, stats, baseline) |

Useful options: `--per-intent N`, `--model gpt-4o-mini`, `--temperature 0.9`, `--concurrency 5`, `--seed 42`,
`--near-threshold 0.95`, `--no-balance`, `--keep-suspects`.

Run the smoke test: `python -m unittest discover tests`

### Streamlit app (UI)

```bash
streamlit run app.py
```

Opens in your browser with four tabs: **Generate** (mock or GPT mode), **Browse transcripts** (chat-style viewer with filters),
**Evaluate** (coverage, diversity, duplicates, label-consistency charts) and **Build dataset** (clean, balance, split,
baseline results, CSV/JSONL downloads). The sidebar controls mode, transcripts per intent, model, temperature and API key.

## 3. Project structure

```
callsynth-ai/
  config/intents.yaml     intents, scenarios, personas, mock text (edit this to add intents)
  callsynth/
    schema.py             Pydantic dataset schema (Conversation, Turn)
    prompts.py            LangChain prompt templates + style hints for diversity
    generator.py          LangChain/GPT pipeline (prompt | llm.with_structured_output) + offline mock
    evaluate.py           structure/PII checks, distinct-n, similarity, duplicates, label consistency
    dataset.py            clean -> balance -> stratified split -> export -> baseline classifier
    spec.py               auto-writes the Week-1 specification document
  run_pipeline.py         CLI
  app.py                  Streamlit UI (streamlit run app.py)
  docs/                   intent_specification.md, responsible_use.md
  data/raw|reports|final  generated outputs (a mock-mode sample is included)
  tests/test_pipeline.py
```

## 4. How it works

1. **Plan**: each sample gets an intent, scenario (round-robin for balanced coverage), random persona, synthetic entities and turn count.
2. **Generate**: LangChain chain `ChatPromptTemplate | ChatOpenAI.with_structured_output(LLMConversation)` returns validated turns;
   style hints and temperature push diversity. Failed calls are counted, not fatal.
3. **Evaluate**: structure (alternating turns, empty turns, PII regex, label leakage), distinct-1/2/3, intra-intent TF-IDF
   similarity, exact + near duplicates, and cross-validated TF-IDF/LogReg intent consistency that flags suspected mislabeled samples.
4. **Build**: drops invalid, duplicate and suspect samples, balances intents, makes a stratified 70/15/15 split, exports data
   and trains a baseline intent classifier.

## 5. Important notes (read before submitting)

- **Mock mode is only for testing the pipeline.** Its text is template-based, so the baseline classifier scores ~100% and
  diversity is low. For your submission, generate with `--mode llm` and report those numbers.
- Re-run `evaluate` after tweaking prompts in `callsynth/prompts.py` or `config/intents.yaml`, and describe the improvement in
  your Week-3 report (the report tables give you before/after evidence).
- Synthetic data can contain unrealistic phrasing or bias; see `docs/responsible_use.md`.
