# Educational Content Expander

[![Built with askThili](https://ask.thili.ai/api/v1/public/projects/a3323fs38j/badge.svg)](https://ask.thili.ai/b/a3323fs38j)

This CLI tool assists educators in transforming brief notes or bullet points into complete, well-formed sentences for lesson plans and educational materials. By leveraging a next-word prediction model trained on relevant educational texts, it provides contextually appropriate expansions, making content creation more efficient.

## What you are building

**Goal.** You will build a command-line interface (CLI) tool that helps educators expand short phrases or bullet points into coherent sentences by generating next-word suggestions based on an n-gram model trained on educational texts.

**Done when.** The CLI tool successfully takes a short input (e.g., a phrase or bullet point) and generates grammatically plausible and contextually relevant expanded sentences using the trained next-word predictor.

## Milestones

Tick these off as you go, and commit after each one.

- [ ] **1. Gather a corpus of educational texts relevant to a subject.**  
      Hint: Identify and preprocess a suitable collection of educational texts.
- [ ] **2. Build the n-gram model, including add-k smoothing.**  
      Hint: Implement n-gram counting and apply add-k smoothing to build your language model.
- [ ] **3. Implement text generation to expand short inputs.**  
      Hint: Use your n-gram model to generate sequences of words, expanding the initial input.
- [ ] **4. Develop a simple CLI for text input and expansion output.**  
      Hint: Design a simple command-line interface to accept user input and display the generated expansions.

## Run it

You need Python 3.12 and git.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then choose a model; see the comments inside
python -m app.cli hello
pytest
```

Your work goes in `app/core.py` (one stub per milestone) and `tests/test_core.py`. The first tests pass already; they
check the plumbing.

## Settings and secrets

Model settings live in `.env`, which is ignored by git. **Never commit `.env` or paste a key into code.** If a key ever
reaches GitHub, treat it as leaked and make a new one.

## Stretch ideas

- Allow the user to specify the desired length of the generated expansion.
- Offer multiple expansion suggestions for the user to choose from.
- Add an option to save the expanded content directly to a text file.
