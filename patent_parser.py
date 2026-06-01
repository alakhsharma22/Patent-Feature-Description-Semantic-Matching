import re
from dataclasses import dataclass

from bs4 import BeautifulSoup


DESCRIPTION_SELECTORS = [
    'section[itemprop="description"]',
    'div[itemprop="description"]',
    '[itemprop="description"]',
    "section.description",
    "div.description",
]

DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass
class PatentData:
    title: str | None
    description_paragraphs: list[dict]
    inventors: list[str]
    current_assignee: str | None
    filing_date: str | None
    publication_date: str | None
    grant_date: str | None
    current_status: str | None


class DescriptionNotFoundError(Exception):
    pass


def parse_patent_page(html: str) -> PatentData:
    soup = BeautifulSoup(html, "html.parser")
    title = extract_title(soup)
    description_paragraphs = extract_description_paragraphs(soup)

    if not description_paragraphs:
        raise DescriptionNotFoundError("Description section could not be extracted.")

    return PatentData(
        title=title,
        description_paragraphs=description_paragraphs,
        inventors=extract_inventors(soup),
        current_assignee=extract_current_assignee(soup),
        filing_date=extract_filing_date(soup),
        publication_date=extract_publication_date(soup),
        grant_date=extract_grant_date(soup),
        current_status=extract_current_status(soup),
    )


def extract_title(soup: BeautifulSoup) -> str | None:
    selectors = [
        'span[itemprop="title"]',
        'meta[name="DC.title"]',
        'meta[property="og:title"]',
        "h1",
        "title",
    ]

    for selector in selectors:
        element = soup.select_one(selector)
        if not element:
            continue

        text = element.get("content") if element.name == "meta" else element.get_text(" ", strip=True)
        text = clean_whitespace(text or "")
        text = re.sub(r"\s*-\s*Google Patents\s*$", "", text)

        if text:
            return text

    return None


def extract_description_paragraphs(soup: BeautifulSoup) -> list[dict]:
    container = None
    for selector in DESCRIPTION_SELECTORS:
        container = soup.select_one(selector)
        if container:
            break

    if not container:
        for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            if "description" in heading.get_text(" ", strip=True).lower():
                container = heading.parent
                break

    if not container:
        return []

    paragraphs = []
    seen_texts = set()
    pid = 1

    p_elements = container.select('p, div.p, [itemprop="paragraph"], [id^="p-"]')
    
    if not p_elements:
        text = get_node_text_without_google_source(container)
        for line in text.splitlines():
            cleaned = clean_whitespace(line)
            if len(cleaned) > 20 and cleaned not in seen_texts:
                paragraphs.append({"id": pid, "text": cleaned})
                seen_texts.add(cleaned)
                pid += 1
        return paragraphs

    for p in p_elements:
        text = get_node_text_without_google_source(p)
        cleaned = clean_whitespace(text)
        
        if len(cleaned) > 20 and cleaned not in seen_texts:
            paragraphs.append({"id": pid, "text": cleaned})
            seen_texts.add(cleaned)
            pid += 1
            
    return paragraphs


def extract_inventors(soup: BeautifulSoup) -> list[str]:
    values = extract_labeled_values(soup, ["Inventor"], accepted_itemprops={"inventor"})
    if values:
        return values

    return select_unique_values(
        soup,
        [
            'dd[itemprop="inventor"]',
            'span[itemprop="inventor"]',
            'meta[itemprop="inventor"]',
            '[itemprop="inventor"]',
        ],
    )


def extract_current_assignee(soup: BeautifulSoup) -> str | None:
    current_values = extract_labeled_values(
        soup,
        ["Current Assignee"],
        accepted_itemprops={"assigneeCurrent"},
    )
    if not current_values:
        current_values = select_unique_values(
            soup,
            [
                'dd[itemprop="assigneeCurrent"]',
                'span[itemprop="assigneeCurrent"]',
                'meta[itemprop="assigneeCurrent"]',
                '[itemprop="assigneeCurrent"]',
            ],
            limit=3,
        )

    if current_values:
        return ", ".join(current_values)

    original_values = extract_labeled_values(
        soup,
        ["Original Assignee"],
        accepted_itemprops={"assigneeOriginal"},
    )
    if not original_values:
        original_values = select_unique_values(
            soup,
            [
                'dd[itemprop="assigneeOriginal"]',
                'span[itemprop="assigneeOriginal"]',
                'meta[itemprop="assigneeOriginal"]',
                '[itemprop="assigneeOriginal"]',
            ],
            limit=3,
        )

    return ", ".join(original_values) if original_values else None


def extract_filing_date(soup: BeautifulSoup) -> str | None:
    return (
        first_date_from_selectors(
            soup,
            [
                'time[itemprop="filingDate"]',
                'span[itemprop="filingDate"]',
                'td[itemprop="filingDate"]',
                '[itemprop="filingDate"]',
            ],
        )
        or first_date_from_values(extract_labeled_values(soup, ["Filing date"], date_only=True))
        or find_event_date(soup, event_keywords=["filed", "application filed"])
    )


def extract_publication_date(soup: BeautifulSoup) -> str | None:
    published_application_date = find_published_application_date(soup)
    if published_application_date:
        return published_application_date

    publication_number = extract_publication_number(soup)
    if publication_number:
        event_date = find_event_date(
            soup,
            event_keywords=["publication"],
            title_contains=publication_number,
        )
        if event_date:
            return event_date

    return (
        first_date_from_selectors(
            soup,
            [
                'time[itemprop="publicationDate"]',
                'span[itemprop="publicationDate"]',
                'td[itemprop="publicationDate"]',
                '[itemprop="publicationDate"]',
            ],
        )
        or first_date_from_values(extract_labeled_values(soup, ["Publication date"], date_only=True))
        or find_event_date(soup, event_keywords=["publication"])
    )


def extract_grant_date(soup: BeautifulSoup) -> str | None:
    return (
        first_date_from_selectors(
            soup,
            [
                'time[itemprop="grantDate"]',
                'span[itemprop="grantDate"]',
                'td[itemprop="grantDate"]',
                '[itemprop="grantDate"]',
            ],
        )
        or first_date_from_values(extract_labeled_values(soup, ["Grant date"], date_only=True))
        or find_event_date(soup, event_keywords=["granted", "application granted", "grant"])
    )


def extract_current_status(soup: BeautifulSoup) -> str | None:
    values = (
        select_unique_values(
            soup,
            [
                'span[itemprop="status"]',
                'dd[itemprop="status"]',
                'meta[itemprop="status"]',
                '[itemprop="legalStatusIfi"]',
            ],
            limit=1,
        )
        or extract_labeled_values(
            soup,
            ["Legal status", "Status"],
            accepted_itemprops={"legalStatusIfi", "status"},
        )
    )

    if values:
        return clean_status(values[0])

    status_event = find_event_status(soup)
    return clean_status(status_event) if status_event else None


def extract_publication_number(soup: BeautifulSoup) -> str | None:
    values = select_unique_values(soup, ['dd[itemprop="publicationNumber"]'], limit=1)
    return values[0] if values else None


def extract_labeled_values(
    soup: BeautifulSoup,
    label_keywords: list[str],
    accepted_itemprops: set[str] | None = None,
    date_only: bool = False,
) -> list[str]:
    for label in soup.select("dt"):
        label_text = clean_whitespace(label.get_text(" ", strip=True))
        if not label_matches(label_text, label_keywords):
            continue

        values: list[str] = []
        sibling = label.find_next_sibling()

        while sibling and sibling.name != "dt":
            candidates = get_value_candidates(sibling, accepted_itemprops)

            for candidate in candidates:
                value = extract_element_value(candidate)
                if date_only:
                    value = extract_date(value)
                if value:
                    values.append(value)

            sibling = sibling.find_next_sibling()

        values = unique_values(values)
        if values:
            return values

    return []


def get_value_candidates(element, accepted_itemprops: set[str] | None):
    if element.name not in {"dd", "span", "time", "meta", "td"}:
        return []

    if not accepted_itemprops:
        return [element]

    candidates = []
    if element.get("itemprop") in accepted_itemprops:
        candidates.append(element)

    for itemprop in accepted_itemprops:
        candidates.extend(element.select(f'[itemprop="{itemprop}"]'))

    return candidates


def select_unique_values(soup: BeautifulSoup, selectors: list[str], limit: int | None = None) -> list[str]:
    values: list[str] = []

    for selector in selectors:
        for element in soup.select(selector):
            value = extract_element_value(element)
            if value:
                values.append(value)
                if limit and len(unique_values(values)) >= limit:
                    return unique_values(values)[:limit]

    return unique_values(values)


def first_date_from_selectors(soup: BeautifulSoup, selectors: list[str]) -> str | None:
    for selector in selectors:
        for element in soup.select(selector):
            date = extract_date(extract_element_value(element))
            if date:
                return date
    return None


def first_date_from_values(values: list[str]) -> str | None:
    for value in values:
        date = extract_date(value)
        if date:
            return date
    return None


def find_event_date(
    soup: BeautifulSoup,
    event_keywords: list[str],
    title_contains: str | None = None,
) -> str | None:
    for event in soup.select('[itemprop="events"]'):
        event_text = clean_whitespace(event.get_text(" ", strip=True))
        event_text_lower = event_text.lower()

        if title_contains and title_contains.lower() not in event_text_lower:
            continue

        if not any(keyword.lower() in event_text_lower for keyword in event_keywords):
            continue

        date_element = event.select_one('time[itemprop="date"], time')
        date = extract_date(extract_element_value(date_element)) if date_element else extract_date(event_text)
        if date:
            return date

    return None


def find_published_application_date(soup: BeautifulSoup) -> str | None:
    for event in soup.select('[itemprop="events"]'):
        event_text = clean_whitespace(event.get_text(" ", strip=True))
        event_text_lower = event_text.lower()

        if "publication" not in event_text_lower:
            continue

        published_number = extract_publication_number_from_event(event_text)
        if not published_number or not is_published_application_number(published_number):
            continue

        date_element = event.select_one('time[itemprop="date"], time')
        date = extract_date(extract_element_value(date_element)) if date_element else extract_date(event_text)
        if date:
            return date

    return None


def extract_publication_number_from_event(event_text: str) -> str | None:
    match = re.search(r"\bPublication of\s+([A-Z]{2}[A-Z0-9.]+)", event_text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def is_published_application_number(publication_number: str) -> bool:
    compact_number = re.sub(r"[^A-Z0-9]", "", publication_number.upper())
    return bool(re.search(r"A\d*$", compact_number))


def find_event_status(soup: BeautifulSoup) -> str | None:
    for event in soup.select('[itemprop="events"]'):
        event_text = clean_whitespace(event.get_text(" ", strip=True))
        if "status" not in event_text.lower():
            continue

        match = re.search(r"\bStatus\s+([A-Za-z ]+?)(?:\s+legal-status|\s+Critical|\s+Current|$)", event_text)
        if match:
            return match.group(1)

    return None


def extract_element_value(element) -> str:
    if not element:
        return ""

    if element.name == "meta":
        return clean_whitespace(element.get("content", ""))

    if element.name == "time" and element.get("datetime"):
        return clean_whitespace(element.get("datetime", ""))

    if element.get("content") and not element.has_attr("bool"):
        return clean_whitespace(element.get("content", ""))

    return clean_whitespace(element.get_text(" ", strip=True))


def extract_date(text: str) -> str | None:
    match = DATE_PATTERN.search(text or "")
    return match.group(0) if match else None


def clean_status(value: str) -> str:
    value = clean_whitespace(value)
    value = re.sub(r"^Status\s+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+legal-status.*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+Critical.*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+Current.*$", "", value, flags=re.IGNORECASE)
    return clean_whitespace(value)


def label_matches(label_text: str, label_keywords: list[str]) -> bool:
    label_text_lower = label_text.lower()
    return any(keyword.lower() in label_text_lower for keyword in label_keywords)


def unique_values(values: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()

    for value in values:
        cleaned = clean_whitespace(value)
        if not cleaned or cleaned in seen:
            continue
        unique.append(cleaned)
        seen.add(cleaned)

    return unique


def extract_claim_blocks(container) -> str:
    claim_nodes = container.select("[itemprop='claim'], claim, div.claim, section.claim, li.claim")

    if not claim_nodes and (
        container.name == "claim"
        or container.get("itemprop") == "claim"
        or "claim" in container.get("class", [])
    ):
        claim_nodes = [container]

    if not claim_nodes:
        claim_nodes = container.select("[itemprop='claimText'], claim-text, div.claim-text")

    blocks: list[str] = []
    seen: set[str] = set()

    for index, node in enumerate(claim_nodes, start=1):
        text = clean_claim_text(get_node_text_without_google_source(node))
        if not text or text in seen:
            continue

        claim_number = find_claim_number(node) or str(index)
        if claim_number and not starts_with_claim_number(text):
            text = f"{claim_number}. {text}"

        blocks.append(text)
        seen.add(text)

    return "\n\n".join(blocks)


def get_node_text_without_google_source(node) -> str:
    for source_text in node.select(".google-src-text"):
        source_text.decompose()

    return node.get_text("\n", strip=True)


def find_claim_number(node) -> str | None:
    for attr in ("num", "n", "data-num"):
        value = node.get(attr)
        if value:
            return normalize_claim_number(value)

    for selector in (".claim-num", ".claim-number", "[itemprop='claimNumber']"):
        element = node.select_one(selector)
        if not element:
            continue
        text = clean_whitespace(element.get_text(" ", strip=True))
        if text:
            return normalize_claim_number(text)

    node_id = node.get("id", "")
    match = re.search(r"(\d+)$", node_id)
    if match:
        return str(int(match.group(1)))

    return None


def normalize_claim_number(value: str) -> str:
    match = re.search(r"\d+", value)
    return str(int(match.group())) if match else value.strip(". ")


def starts_with_claim_number(text: str) -> bool:
    return bool(re.match(r"^\s*(claim\s+)?\d+[\).\s]", text, flags=re.IGNORECASE))


def clean_claim_text(text: str) -> str:
    text = re.sub(r"\bClaims?\s*\(\s*\d+\s*\)", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\bTranslated from\s+[A-Za-z]+\b", "\n", text, flags=re.IGNORECASE)

    lines = []

    for line in text.splitlines():
        cleaned = clean_whitespace(line)
        if not cleaned:
            continue
        if re.fullmatch(r"Claims?(\s*\(\s*\d+\s*\))?", cleaned, flags=re.IGNORECASE):
            continue
        if cleaned.lower() == "translated from korean":
            continue
        lines.append(cleaned)

    return "\n".join(lines).strip()


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
