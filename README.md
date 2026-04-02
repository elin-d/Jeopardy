# Jeopardy Question Answering Bot

A small interactive Python CLI that trains a `Doc2Vec` model on Jeopardy questions and answers, then tries to answer user prompts by finding the most similar known question.

## How it works

- Loads Jeopardy question/answer pairs from `jeopardy.json`
- Tokenizes and lowercases question text with `nltk`
- Trains a `gensim` `Doc2Vec` model on the question corpus
- Repeatedly asks for user input and prints the answer for the most similar Jeopardy question

## Project files

- `main.py` - application entry point
- `jeopardy.json` - required dataset file, not included in this checkout

## Requirements

- Python 3
- `nltk`
- `gensim`

Install dependencies:

```bash
pip install nltk gensim
```

If needed, install the NLTK tokenizer data:

```bash
python -m nltk.downloader punkt
```

## Dataset format

Place a `jeopardy.json` file in the project root. It should contain a JSON array of objects with `question` and `answer` fields:

```json
[
  {
    "question": "This planet is known as the Red Planet",
    "answer": "Mars"
  }
]
```

## Run

```bash
python main.py
```

Then type a question when prompted. Enter `no` when asked if you want to continue to exit the program.

## Notes

- The model is trained from scratch on every run, so startup time depends on dataset size.
- Very small datasets may produce weak similarity results.
