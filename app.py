import re

from dotenv import load_dotenv
from flask import Flask, render_template, request

from semantic_matcher import match_features_to_paragraphs, group_matches_by_feature
from llm_client import LLMError, translate_metadata_to_english
from patent_fetcher import FetchError, fetch_patent_page
from patent_parser import DescriptionNotFoundError, parse_patent_page


load_dotenv()

app = Flask(__name__)

PATENT_NUMBER_PATTERN = re.compile(r"^[A-Za-z0-9.-]{3,50}$")


def is_valid_patent_number(patent_number: str) -> bool:
    return bool(PATENT_NUMBER_PATTERN.fullmatch(patent_number))


def build_display_metadata(patent_data) -> dict:
    metadata = {
        "title": patent_data.title,
        "inventors": patent_data.inventors,
        "current_assignee": patent_data.current_assignee,
        "current_status": patent_data.current_status,
    }
    translated_metadata = translate_metadata_to_english(metadata)

    return {
        "title": display_value(translated_metadata.get("title")),
        "inventors": translated_metadata.get("inventors", []),
        "current_assignee": display_value(translated_metadata.get("current_assignee")),
        "filing_date": display_value(patent_data.filing_date),
        "publication_date": display_value(patent_data.publication_date),
        "grant_date": display_value(patent_data.grant_date),
        "current_status": display_value(translated_metadata.get("current_status")),
    }


def display_value(value) -> str:
    if value is None:
        return "N/A"

    cleaned = str(value).strip()
    return cleaned if cleaned else "N/A"


def render_result_page(
    patent_number: str,
    features: list[str],
    source_url: str,
    metadata: dict | None = None,
    matched_paragraphs: list[dict] | None = None,
    grouped_matches: list[dict] | None = None,
    error: str | None = None,
):
    metadata = metadata or {}
    inventors = metadata.get("inventors") or []

    patent_details = [
        ("Filing date", display_value(metadata.get("filing_date"))),
        ("Publication date", display_value(metadata.get("publication_date"))),
        ("Grant date", display_value(metadata.get("grant_date"))),
        ("Current status", display_value(metadata.get("current_status"))),
    ]

    return render_template(
        "result.html",
        patent_number=patent_number,
        features=features,
        source_url=source_url,
        title=display_value(metadata.get("title")) if metadata else None,
        inventors_display=", ".join(inventors) if inventors else "N/A",
        current_assignee=display_value(metadata.get("current_assignee")) if metadata else None,
        patent_details=patent_details if metadata else [],
        matched_paragraphs=matched_paragraphs,
        grouped_matches=grouped_matches,
        error=error,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    patent_number = request.form.get("patent_number", "").strip().upper()
    features_input = request.form.get("features", "")
    
    features_list = [f.strip() for f in features_input.split("\n") if f.strip()]

    if not patent_number:
        return render_template(
            "index.html",
            error="Please enter a patent number.",
            patent_number=patent_number,
            features=features_input,
        )

    if not is_valid_patent_number(patent_number):
        return render_template(
            "index.html",
            error="Please enter a valid patent number using letters, numbers, dots, or hyphens.",
            patent_number=patent_number,
            features=features_input,
        )
        
    if not features_list:
        return render_template(
            "index.html",
            error="Please enter at least one product/idea feature.",
            patent_number=patent_number,
            features=features_input,
        )
        
    if len(features_input) > 5000:
        return render_template(
            "index.html",
            error="Feature text is too long. Please reduce the number of features.",
            patent_number=patent_number,
            features=features_input,
        )

    source_url = f"https://patents.google.com/patent/{patent_number}/en"
    display_metadata = None
    matched_paragraphs = []

    try:
        fetched_page = fetch_patent_page(patent_number)
        source_url = fetched_page.url
        patent_data = parse_patent_page(fetched_page.html)
        display_metadata = build_display_metadata(patent_data)
        
        matched_paragraphs = match_features_to_paragraphs(
            features_text=features_list,
            paragraphs=patent_data.description_paragraphs
        )
        grouped_matches = group_matches_by_feature(
            features_text=features_list,
            matches=matched_paragraphs
        )
    except FetchError as error:
        return render_result_page(
            patent_number=patent_number,
            features=features_list,
            source_url=error.source_url or source_url,
            error=f"Could not fetch the patent page: {error}",
        )
    except DescriptionNotFoundError:
        return render_result_page(
            patent_number=patent_number,
            features=features_list,
            source_url=source_url,
            error="The Description section could not be extracted from this Google Patents page.",
        )
    except LLMError as error:
        return render_result_page(
            patent_number=patent_number,
            features=features_list,
            source_url=source_url,
            metadata=display_metadata,
            error=f"Could not perform semantic matching. Please check the API key and models. Details: {error}",
        )
    except Exception as error:
        return render_result_page(
            patent_number=patent_number,
            features=features_list,
            source_url=source_url,
            metadata=display_metadata,
            error=f"An unexpected error occurred: {error}",
        )

    return render_result_page(
        patent_number=patent_number,
        features=features_list,
        source_url=source_url,
        metadata=display_metadata,
        matched_paragraphs=matched_paragraphs,
        grouped_matches=grouped_matches,
    )


if __name__ == "__main__":
    app.run(debug=True)
