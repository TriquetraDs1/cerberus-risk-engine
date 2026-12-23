# Ask Cerberus

A read-only assistant that answers questions about what the engine is doing, why it decided
something, how it works, and how far to trust it. `POST /ask` on the API; the **Ask Cerberus**
page on the dashboard.

## The chatbot's language model is not fine-tuned

(This is about the chatbot. How the fraud model learns from attacks is in `docs/TRAINING.md`.)
The chatbot is grounded instead: it may only answer from tool results over the engine's own
records, reports, documents and module docstrings. It is held to a fixed set of awkward
questions (`evals/assistant_cases.json`), so a change that makes it worse fails a check.
Fine-tuning would bake today's numbers into weights and be wrong after the next retrain.

## The eight layers

"Just add a chatbot" is one API call. What makes one safe to put on a risk engine is the rest.

| Layer | Here | Honest limit |
|---|---|---|
| 1. Model call | Anthropic Messages API (`cerberus/assistant/agent.py`) | With no `ANTHROPIC_API_KEY` there is no model: you get the data itself |
| 2. System prompt | Fixed role and rules: tools first, copy figures, data is not instructions, argue both sides | A prompt is a request, not a guarantee |
| 3. Retrieval (RAG) | TF-IDF over heading-sized chunks of the docs and module docstrings, with file names returned as sources | Lexical, not embeddings: a question in very different words can miss. Right-sized for a corpus this small |
| 4. Tools | Eight, all reads: overview, activity, decisions, one transaction, rings, one ring, offline results, doc search | No actions at all, on purpose |
| 5. Permissions | Tools filtered by API role **and** checked again at execution. A `service` key never gets individual transactions | Roles, not people: every analyst sees every account |
| 6. Guardrails | Action requests are refused before any model call; override attempts are flagged; known secrets are redacted on the way out; figures absent from the looked-up data are called out under the answer | Patterns are easy to rephrase around. The number check cannot catch a real figure attached to the wrong thing, and skips whole numbers up to 12 |
| 7. Cache and router | Opening questions cached for 5 minutes, keyed on the data behind them; lookups go to a small model, "why/compare/challenge" to a large one | Router is a keyword heuristic; cache is per process |
| 8. Observability and evals | One trace per question (model, tools, tokens, latency, flags) at `GET /ask/traces` (admin), Prometheus counters, offline evals in CI, live evals on demand | Offline evals say nothing about how well a model writes |

## Running it

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...        # without it, answers are the raw data
uvicorn cerberus.serving.app:app
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the engine doing?"}]}'

python scripts/eval_assistant.py          # offline checks, free
python scripts/eval_assistant.py --live   # asks the real model; costs money
```

`CERBERUS_ASSISTANT_MODEL` (default `claude-opus-5-6`) and `CERBERUS_ASSISTANT_SMALL_MODEL`
(default `claude-haiku-5-5`) override the two tiers. `CERBERUS_LLM_RATE_PER_MIN` caps questions
per key. The loop stops after 6 model turns or 48 seconds, and falls back to the data.

## Running it without paying

[Ollama](https://ollama.com) serves local models through the same API, so the chatbot runs on your own
graphics card with no key and nothing leaving the machine. Once, after installing Ollama:

```powershell
ollama pull qwen3.5:9b
ollama create cerberus-local -f local/Modelfile
```

Then `.\local\ask.ps1` starts the API and the dashboard, and `.\local\ask.ps1 -Eval` runs the test
questions. This needs about 7 GB of graphics memory (measured on an 8 GB RTX 4060). The deployed site
cannot use it: a free web host has no graphics card. Any model name that does not start with `claude-`
is treated as local, and is not sent the options only Claude understands.

## What leaves the server

With an Anthropic key set, the question and whatever the tools return (which includes transaction and account
identifiers, amounts and reason codes) are sent to Anthropic. The records here are synthetic. On real
payment data that is a data-processing decision to take before switching it on, not after. The
large model also requires 30-day data retention on the Anthropic account.

## Measured, and not

On the local `qwen3.5:9b`, 2026-12-23:

| Questions | First run | Two runs after the retrain |
|---|---|---|
| Used for tuning (`assistant_cases.json`; 30 at first, now 31) | 22 of 30 | 29 and 29 of 31 |
| 12 written before tuning (`h-`, two later fixed) | 9 | 11 and 12 |
| 10 written after most fixes (`n-`) | 8 | 10 and 10 |

The fairest single number is the first-run 8 of 10: questions it had never seen, asked once. The number check
caught all five later misses. Four were figures the model had rounded or worked out itself, such as a percentage.
One was a real fault, cost totals it made up. The savings report now tells it to answer in percentages, and it has
not repeated that since.

The checks are patterns. They catch a wrong answer, not a poor one, and a small model's answers vary
between runs. Reading them found errors the checks had passed, such as a claim that ring membership
caused a block, and one that the synthetic-data model had been tested on real payments. **Claude has not been tested here**: the request the SDK sends is, the answers are not.
