Thinker
======

A self-learning AI agent that teaches itself by asking questions, searching the web, and fine-tuning a local model — one topic at a time.

The idea
--------

Most AI assistants answer a question and stop. **Thinker** keeps going.

The goal is to build a lightweight agent that behaves like a curious researcher:

1. **You ask a question** — e.g. "What is quantum entanglement?"
2. **It searches the web** — Tavily RAG pulls real answers and sources.
3. **It learns locally** — a Hugging Face student model is fine-tuned on that knowledge using LoRA adapters (no full retraining).
4. **It gets curious** — the model generates follow-up questions (why, how, what if, assumptions, limitations).
5. **It keeps exploring** — follow-ups go into a priority queue and the loop repeats, going deeper up to a configurable depth.

Over time, the student model accumulates knowledge through saved LoRA adapters in `adapters/latest`. The agent doesn't just retrieve — it **learns and branches out** on its own.

```
You ask a question
        │
        ▼
   Web search (RAG)
        │
        ▼
  Fine-tune student model (LoRA)
        │
        ▼
 Generate follow-up questions
        │
        ▼
  Queue & repeat (deeper)
```

How it works
------------

| Component | Role |
|-----------|------|
| `main.py` | CLI + background worker thread |
| `queue_manager.py` | Persistent question queue (`storage/learning_queue.json`) |
| `rag/rag.py` | Web search via Tavily, builds training examples |
| `learner/model.py` | Hugging Face causal LM + LoRA adapter load/save |
| `learner/finetune.py` | Single-step LoRA training on each example |
| `learner/q_generator.py` | Generates curious follow-up questions |
| `learner/prompts.py` | Prompt templates for question generation |

Quick start
-----------

1. Create a Python virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate it:

   - **Windows:** `.\.venv\Scripts\Activate`
   - **macOS/Linux:** `source .venv/bin/activate`

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file with your API keys:

   ```env
   HF_TOKEN=your_huggingface_token
   HF_STUDENT_MODEL=your_model_id
   TAVILY_API_KEY=your_tavily_key
   ```

5. Run the agent:

   ```bash
   python main.py
   ```

6. Type a question at the `Ask >` prompt. Type `exit` to quit and save the adapter.

Configuration
-------------

| Setting | Location | Default | Description |
|---------|----------|---------|-------------|
| Max depth | `main.py` | `3` | How many levels of follow-up questions to explore |
| Save interval | `main.py` | `10` | Save LoRA adapter every N processed questions |
| Adapter path | `config.py` | `adapters/latest` | Where trained weights are stored |

Notes
-----

- This README is intentionally short and approachable — emojis are used sparingly to humanize the text.
- A GPU is recommended but not required; the model falls back to CPU automatically.
- If something feels unclear, open an issue or a PR with suggested wording.

Contributing
------------

Small, focused changes are welcome. Keep the code readable and the scope narrow.

License
-------

Check the repository for a LICENSE file or ask the maintainer.
