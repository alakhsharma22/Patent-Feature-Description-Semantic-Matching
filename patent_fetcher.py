from dataclasses import dataclass
from urllib.parse import quote

import requests


GOOGLE_PATENTS_BASE_URL = "https://patents.google.com/patent"
REQUEST_TIMEOUT_SECONDS = 15
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0 Safari/537.36"
)


@dataclass
class FetchedPatentPage:
    html: str
    url: str


class FetchError(Exception):
    def __init__(self, message: str, source_url: str | None = None):
        super().__init__(message)
        self.source_url = source_url


def build_google_patents_url(patent_number: str, english: bool = True) -> str:
    safe_patent_number = quote(patent_number.strip(), safe="")
    suffix = "/en" if english else ""
    return f"{GOOGLE_PATENTS_BASE_URL}/{safe_patent_number}{suffix}"


def fetch_patent_page(patent_number: str) -> FetchedPatentPage:
    headers = {"User-Agent": USER_AGENT}
    urls_to_try = [
        build_google_patents_url(patent_number, english=True),
        build_google_patents_url(patent_number, english=False),
    ]
    failure_messages: list[str] = []

    for url in urls_to_try:
        try:
            response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
        except requests.Timeout:
            failure_messages.append(f"{url} timed out")
            continue
        except requests.RequestException as error:
            failure_messages.append(f"{url} returned an error: {error}")
            continue

        html = decode_response_text(response)

        if html.strip():
            return FetchedPatentPage(html=html, url=url)

        failure_messages.append(f"{url} returned an empty page")

    raise FetchError("; ".join(failure_messages), source_url=urls_to_try[0])


def decode_response_text(response: requests.Response) -> str:
    content_type = response.headers.get("content-type", "").lower()

    if "charset=" not in content_type:
        response.encoding = response.apparent_encoding or "utf-8"

    return response.text
