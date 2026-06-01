import json
import os
from abc import ABC, abstractmethod


MAX_CLAIMS_CHARS = 24000
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class LLMError(Exception):
    pass


class ClaimsSummarizer(ABC):
    @abstractmethod
    def summarize(self, prompt: str) -> str:
        raise NotImplementedError


class OpenAIClaimsSummarizer(ClaimsSummarizer):
    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set.")

        try:
            from openai import OpenAI
        except ImportError as error:
            raise LLMError("The openai package is not installed.") from error

        self.client = OpenAI(api_key=api_key)
        self.model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)

    def summarize(self, prompt: str) -> str:
        try:
            response = self.client.responses.create(
                model=self.model,
                input=prompt,
                max_output_tokens=600,
            )
        except Exception as error:
            raise LLMError(str(error)) from error

        summary = getattr(response, "output_text", None)
        if not summary:
            summary = extract_openai_text(response)

        return ensure_summary(summary)


class GeminiClaimsSummarizer(ClaimsSummarizer):
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")

        try:
            from google import genai
        except ImportError as error:
            raise LLMError("The google-genai package is not installed.") from error

        self.client = genai.Client(api_key=api_key)
        self.model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    def summarize(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as error:
            raise LLMError(str(error)) from error

        return ensure_summary(getattr(response, "text", ""))


def summarize_claims(patent_number: str, title: str | None, claims: str) -> str:
    prompt = build_prompt(
        patent_number=patent_number,
        title=title or "Not available",
        claims=prepare_claims_for_prompt(claims),
    )
    summarizer = get_summarizer()
    return summarizer.summarize(prompt)


def translate_metadata_to_english(metadata: dict) -> dict:
    normalized_metadata = normalize_metadata_for_translation(metadata)

    if not metadata_needs_translation(normalized_metadata):
        return normalized_metadata

    prompt = build_metadata_translation_prompt(normalized_metadata)

    try:
        response_text = get_summarizer().summarize(prompt)
        translated_metadata = parse_metadata_json(response_text)
    except Exception:
        return normalized_metadata

    return validate_translated_metadata(normalized_metadata, translated_metadata)


def get_summarizer() -> ClaimsSummarizer:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        return OpenAIClaimsSummarizer()

    if provider == "gemini":
        return GeminiClaimsSummarizer()

    raise LLMError("LLM_PROVIDER must be either 'openai' or 'gemini'.")


def prepare_claims_for_prompt(claims: str) -> str:
    if len(claims) <= MAX_CLAIMS_CHARS:
        return claims

    return (
        claims[:MAX_CLAIMS_CHARS]
        + "\n\n[Claims text was truncated because it was very long. Summarize only the text provided.]"
    )


def build_prompt(patent_number: str, title: str, claims: str) -> str:
    return f"""You are a patent claims summarization assistant.

Your task is to summarize the Claims section of a patent in simple English.

Rules:
- Focus only on the claims.
- Use the title only as light context.
- If the claims are not in English, translate the meaning into English before summarizing.
- Write around 200 words.
- Use simple, non-legal language.
- Explain what the claims appear to cover.
- Do not invent facts.
- Do not give legal advice.
- Do not discuss infringement, validity, or patentability.
- If the claims are unclear or incomplete, mention that briefly.

Return only the summary text. Do not return JSON.

Patent number:
{patent_number}

Title:
{title}

Claims:
{claims}
"""


def build_metadata_translation_prompt(metadata: dict) -> str:
    metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2)

    return f"""You are a patent metadata translation assistant.

Translate the following patent metadata into English.
Keep dates unchanged.
Keep patent numbers unchanged.
Keep organization names factual.
Do not invent missing values.
If a value is empty, null, or "N/A", return "N/A".
Return only valid JSON.

Input JSON:
{metadata_json}

Expected output JSON shape:
{{
  "title": "...",
  "inventors": ["...", "..."],
  "current_assignee": "...",
  "current_status": "..."
}}
"""


def normalize_metadata_for_translation(metadata: dict) -> dict:
    return {
        "title": clean_metadata_string(metadata.get("title")),
        "inventors": clean_metadata_list(metadata.get("inventors")),
        "current_assignee": clean_metadata_string(metadata.get("current_assignee")),
        "current_status": clean_metadata_string(metadata.get("current_status")),
    }


def metadata_needs_translation(metadata: dict) -> bool:
    values = [
        metadata.get("title", ""),
        metadata.get("current_assignee", ""),
        metadata.get("current_status", ""),
        *metadata.get("inventors", []),
    ]
    return any(contains_non_ascii_text(value) for value in values)


def contains_non_ascii_text(value: str) -> bool:
    return any(ord(character) > 127 for character in value or "")


def parse_metadata_json(response_text: str) -> dict:
    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise LLMError("Metadata translation did not return a JSON object.")

    return parsed


def validate_translated_metadata(original: dict, translated: dict) -> dict:
    return {
        "title": clean_metadata_string(translated.get("title"), fallback=original["title"]),
        "inventors": clean_metadata_list(translated.get("inventors"), fallback=original["inventors"]),
        "current_assignee": clean_metadata_string(
            translated.get("current_assignee"),
            fallback=original["current_assignee"],
        ),
        "current_status": clean_metadata_string(
            translated.get("current_status"),
            fallback=original["current_status"],
        ),
    }


def clean_metadata_string(value, fallback: str = "N/A") -> str:
    if value is None:
        return fallback

    if isinstance(value, list):
        value = ", ".join(str(item) for item in value)

    cleaned = str(value).strip()
    return cleaned if cleaned else fallback


def clean_metadata_list(value, fallback: list[str] | None = None) -> list[str]:
    if fallback is None:
        fallback = []

    if value is None:
        return fallback

    if isinstance(value, str):
        if value.strip().upper() == "N/A":
            return []
        parts = value.split(",")
    elif isinstance(value, list):
        parts = value
    else:
        return fallback

    cleaned_parts = [str(part).strip() for part in parts if str(part).strip()]
    cleaned_parts = [part for part in cleaned_parts if part.upper() != "N/A"]
    return cleaned_parts if cleaned_parts else fallback


def extract_openai_text(response) -> str:
    parts: list[str] = []

    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(text)

    return "\n".join(parts)


def ensure_summary(summary: str | None) -> str:
    cleaned = (summary or "").strip()
    if not cleaned:
        raise LLMError("The LLM returned an empty summary.")
    return cleaned


def get_embeddings(texts: list[str], format_type: str | None = None) -> list[list[float]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set.")
    
    try:
        from google import genai
    except ImportError as error:
        raise LLMError("The google-genai package is not installed.") from error
        
    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    
    embeddings = []
    
    for text in texts:
        formatted_text = text
        if format_type == "feature":
            formatted_text = f"task: search result | query: {text}"
        elif format_type == "paragraph":
            formatted_text = f"title: none | text: {text}"
            
        try:
            response = client.models.embed_content(
                model=model,
                contents=formatted_text
            )
            if hasattr(response, 'embeddings') and response.embeddings:
                embeddings.append(response.embeddings[0].values)
            else:
                raise LLMError("Unexpected response format from embedding API")
        except Exception as error:
            raise LLMError(f"Embedding failed: {error}") from error
            
    return embeddings


def rerank_matches(features: list[dict], candidate_paragraphs: list[dict]) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set.")
        
    try:
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise LLMError("The google-genai package is not installed.") from error
        
    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    
    features_text = json.dumps(features, indent=2)
    paragraphs_text = json.dumps(candidate_paragraphs, indent=2)
    
    prompt = f"""You are a semantic matching assistant.
You will be given a list of features and a list of candidate patent description paragraphs.
Your task is to judge the semantic correspondence between each feature and the paragraphs.

Return ONLY a JSON object with the following schema:
{{
  "matches": [
    {{
      "paragraph_id": integer,
      "matched_feature_ids": [integer],
      "score": float (0.0 to 1.0),
      "match_strength": "strong" | "medium" | "weak" | "none",
      "reason": "short explanation"
    }}
  ]
}}

Rules:
- Do not invent paragraphs. Only use paragraph_ids from the candidate_paragraphs list.
- A paragraph can match multiple features. Include all matched feature IDs.
- Be critical. Only match if there's real semantic overlap.
- Score should be between 0.0 and 1.0. 1.0 is a perfect match.

Features:
{features_text}

Candidate Paragraphs:
{paragraphs_text}
"""
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        return json.loads(getattr(response, "text", "{}"))
    except Exception as error:
        raise LLMError(f"Reranking failed: {error}") from error
