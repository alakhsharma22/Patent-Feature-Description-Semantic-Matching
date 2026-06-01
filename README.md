# Patent Feature Matcher

A simple proof-of-concept Flask web app that accepts a patent number and a list of product/idea features, fetches the Google Patents page, extracts the Description section paragraphs, and uses Gemini to semantically match the features against the paragraphs.

This is a proof of concept and not legal advice.

## Semantic Matching vs Keyword Matching

Unlike keyword matching, this application uses **Semantic Embeddings** to understand the *meaning* of the features and the patent description. For example, if your feature is "wireless energy transfer", it will match paragraphs discussing "inductive charging" or "transmitting power without cables" even if the exact keywords do not appear. 

It accomplishes this via:
1. Extracting description paragraphs.
2. Generating embeddings for both features and paragraphs using `gemini-embedding-2`.
3. Computing cosine similarity to find top candidate matches.
4. (Optional) Re-ranking the candidates using `gemini-2.5-flash` to get a structured JSON response with match strength and reasoning.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Ensure you set your API keys and configuration in `.env`.

```bash
python app.py
```

Open:
```text
http://127.0.0.1:5000
```

## API keys & Configuration

Put your API key and configuration in `.env`. 

For this application, it is configured to use Gemini models:

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
ENABLE_LLM_RERANK=true
MATCH_THRESHOLD=0.55
TOP_K_PER_FEATURE=8
```

Do not hardcode API keys in the Python files.

## Test patent

Try:

```text
KR102254491B1
CN115310775B
US10000000B2
```

The app builds this Google Patents URL first:

```text
https://patents.google.com/patent/KR102254491B1/en
```

If the English URL fails, it tries:

```text
https://patents.google.com/patent/KR102254491B1
```

## Notes

- The app extracts inventors, current assignee, filing date, publication date, grant date, current status.
- Non-English title, inventor, assignee, and status metadata may be translated into English.
- The generated semantic match is automated and not legal advice.
- The result page groups matched patent description paragraphs by each input feature, making it easier to create reports. Paragraphs that match multiple features may appear under multiple feature sections.
