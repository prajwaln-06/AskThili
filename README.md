# Educational Content Expander

[![Built with askThili](https://ask.thili.ai/api/v1/public/projects/a3323fs38j/badge.svg)](https://ask.thili.ai/b/a3323fs38j)

This CLI tool assists educators in transforming brief notes or bullet points into complete, well-formed sentences for lesson plans and educational materials. By leveraging a next-word prediction model trained on relevant educational texts, it provides contextually appropriate expansions, making content creation more efficient.

## What you are building

**Goal.** You will build a command-line interface (CLI) tool that helps educators expand short phrases or bullet points into coherent sentences by generating next-word suggestions based on an n-gram model trained on educational texts.

**Done when.** The CLI tool successfully takes a short input (e.g., a phrase or bullet point) and generates grammatically plausible and contextually relevant expanded sentences using the trained next-word predictor.

## Milestones

Tick these off as you go, and commit after each one.

- [x] **1. Gather a corpus of educational texts relevant to a subject.**  
      Hint: Identify and preprocess a suitable collection of educational texts.
- [x] **2. Build the n-gram model, including add-k smoothing.**  
      Hint: Implement n-gram counting and apply add-k smoothing to build your language model.
- [x] **3. Implement text generation to expand short inputs.**  
      Hint: Use your n-gram model to generate sequences of words, expanding the initial input.
- [x] **4. Develop a simple CLI for text input and expansion output.**  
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

## Use it

No AI model or API key is needed. The predictor runs fully on your laptop.

```bash
python -m app.cli expand "plants need"
python -m app.cli expand "the water cycle" --count 3 --seed 4
python -m app.cli expand "the sun" --words 8 --save lesson.txt
```

On Windows, activate with `.venv\Scripts\activate` and use `copy` instead of `cp`.

## How it works

1. **Corpus:** `corpus/science.txt` holds original school science sentences. The text is lowercased and split into
   sentences and words. Punctuation such as commas is removed.
2. **Model:** a 4-gram model counts which word follows the previous 3 words (and also 2, 1 and 0 words).
3. **Add-k smoothing:** `P(word | context) = (count(context, word) + k) / (count(context) + k * V)`,
   where `V` is the vocabulary size and `k = 0.1`.
4. **Generation:** if a context was never seen, the model backs off to a shorter one. It samples from the top 3
   words that were really seen, using their smoothed probabilities, and blocks repeated 3-word phrases.

In an AI-assisted comparison of 2 and 3 previous words, using 3 gave fewer very long run-on sentences,
but there was less variety and more sentences copied from the corpus.

## Limitations

- **Check every fact.** The model joins word patterns and does not understand them. For example, it wrote
  "the water cycle describes how water moves around the sun once every year", which is wrong.
- Some sentences are not grammatical, such as "leaves of a plant hold it firmly in the soil" after a longer start.
- The corpus is small, so some phrases give only one suggestion.
- The last word you type must appear in the corpus.
- Output is lowercased apart from the first letter.

## Settings and secrets

Model settings live in `.env`, which is ignored by git. **Never commit `.env` or paste a key into code.** If a key ever
reaches GitHub, treat it as leaked and make a new one.

## Stretch ideas

- Done: choose the maximum length (`--words`).
- Done: show several suggestions (`--count`).
- Done: save to a text file (`--save`).
