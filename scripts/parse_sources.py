from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "download_manifest.json"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCUMENTS_PATH = PROCESSED_DIR / "documents.jsonl"
SUMMARY_PATH = PROCESSED_DIR / "documents_summary.json"


def clean_text(text: str) -> str:
    if any(marker in text for marker in ("â€™", "â€œ", "â€", "Ã", "Â")):
        try:
            repaired = text.encode("latin-1").decode("utf-8")
            if repaired.count("�") <= text.count("�"):
                text = repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

    replacements = {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": "-",
        "\u2013": "-",
        "\u202f": " ",
        "\u200b": "",
        "\ufeff": "",
        "Â": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace("\xa0", " ")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(path: Path) -> tuple[str, str]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = clean_text(soup.title.get_text(" ", strip=True) if soup.title else path.stem)
    main = soup.find("main") or soup.find("article") or soup.body or soup

    blocks: list[str] = []
    for node in main.find_all(["h1", "h2", "h3", "p", "li"]):
        text = clean_text(node.get_text(" ", strip=True))
        if len(text) >= 20:
            blocks.append(text)

    if not blocks:
        blocks = [clean_text(main.get_text("\n", strip=True))]

    deduped_blocks: list[str] = []
    for block in blocks:
        if not deduped_blocks or deduped_blocks[-1] != block:
            deduped_blocks.append(block)

    text = "\n\n".join(dict.fromkeys(deduped_blocks))
    return title, text


def parse_nei(item: dict, path: Path) -> list[dict]:
    title, text = html_to_text(path)
    return [
        {
            "doc_id": item["id"],
            "title": title,
            "text": text,
            "topic": item["topic"],
            "publisher": item["publisher"],
            "source_url": item["url"],
            "source_type": item["source_type"],
            "document_kind": "knowledge_page",
        }
    ]


def parse_clinicaltrials(item: dict, path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    protocol = payload.get("protocolSection", {})
    ident = protocol.get("identificationModule", {})
    status = protocol.get("statusModule", {})
    sponsor = protocol.get("sponsorCollaboratorsModule", {})
    desc = protocol.get("descriptionModule", {})
    conditions = protocol.get("conditionsModule", {})
    design = protocol.get("designModule", {})
    arms = protocol.get("armsInterventionsModule", {})
    outcomes = protocol.get("outcomesModule", {})
    eligibility = protocol.get("eligibilityModule", {})

    sections = [
        f"Study title: {ident.get('briefTitle', 'Unknown study')}",
        f"NCT ID: {ident.get('nctId', 'Unknown')}",
        f"Sponsor: {sponsor.get('leadSponsor', {}).get('name', 'Unknown')}",
        f"Overall status: {status.get('overallStatus', 'Unknown')}",
        f"Study type: {design.get('studyType', 'Unknown')}",
        f"Summary: {desc.get('briefSummary', 'No summary provided.')}",
        "Conditions: " + ", ".join(conditions.get("conditions", [])),
        "Keywords: " + ", ".join(conditions.get("keywords", [])),
        "Interventions: "
        + "; ".join(
            f"{intervention.get('type', 'Unknown')}: {intervention.get('name', 'Unknown')}"
            for intervention in arms.get("interventions", [])
        ),
        "Primary outcomes: "
        + "; ".join(outcome.get("measure", "Unknown outcome") for outcome in outcomes.get("primaryOutcomes", [])),
        f"Eligibility criteria: {eligibility.get('eligibilityCriteria', 'Not provided')}",
    ]

    text = clean_text("\n\n".join(part for part in sections if part.strip() and not part.endswith(": ")))
    return [
        {
            "doc_id": item["id"],
            "title": ident.get("briefTitle", item["id"]),
            "text": text,
            "topic": item["topic"],
            "publisher": item["publisher"],
            "source_url": item["url"],
            "source_type": item["source_type"],
            "document_kind": "clinical_trial",
            "nct_id": ident.get("nctId"),
            "status": status.get("overallStatus"),
        }
    ]


def parse_openfda(item: dict, path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    documents: list[dict] = []

    for idx, result in enumerate(results):
        if "event_type" in result:
            device = (result.get("device") or [{}])[0]
            title = f"{device.get('brand_name', 'Unknown device')} event report"
            text = clean_text(
                "\n\n".join(
                    [
                        f"Event type: {result.get('event_type', 'Unknown')}",
                        f"Generic device: {device.get('generic_name', 'Unknown')}",
                        f"Brand name: {device.get('brand_name', 'Unknown')}",
                        f"Manufacturer: {device.get('manufacturer_d_name', 'Unknown')}",
                        f"Model number: {device.get('model_number', 'Unknown')}",
                        f"Date of event: {result.get('date_of_event', 'Unknown')}",
                        f"Date received: {result.get('date_received', 'Unknown')}",
                    ]
                )
            )
            kind = "device_event"
        elif "classification_process" in result or "device_class" in result:
            title = f"{result.get('device_name', 'Unknown device')} classification"
            text = clean_text(
                "\n\n".join(
                    [
                        f"Device name: {result.get('device_name', 'Unknown')}",
                        f"Medical specialty: {result.get('medical_specialty_description', 'Unknown')}",
                        f"Review panel: {result.get('review_panel', 'Unknown')}",
                        f"Device class: {result.get('device_class', 'Unknown')}",
                        f"Regulation number: {result.get('regulation_number', 'Unknown')}",
                        f"Definition: {result.get('definition', 'No definition provided')}",
                    ]
                )
            )
            kind = "device_classification"
        else:
            title = f"{result.get('product_description', 'Unknown product')} recall"
            text = clean_text(
                "\n\n".join(
                    [
                        f"Product description: {result.get('product_description', 'Unknown')}",
                        f"Reason for recall: {result.get('reason_for_recall', 'Unknown')}",
                        f"Classification: {result.get('classification', 'Unknown')}",
                        f"Recalling firm: {result.get('recalling_firm', 'Unknown')}",
                        f"Recall initiation date: {result.get('recall_initiation_date', 'Unknown')}",
                        f"Status: {result.get('status', 'Unknown')}",
                    ]
                )
            )
            kind = "device_recall"

        documents.append(
            {
                "doc_id": f"{item['id']}_{idx:03d}",
                "title": clean_text(title),
                "text": text,
                "topic": item["topic"],
                "publisher": item["publisher"],
                "source_url": item["url"],
                "source_type": item["source_type"],
                "document_kind": kind,
            }
        )

    return documents


def parse_item(item: dict) -> list[dict]:
    path = ROOT / item["output_file"]
    publisher = item["publisher"]
    if publisher == "National Eye Institute":
        return parse_nei(item, path)
    if publisher == "ClinicalTrials.gov":
        return parse_clinicaltrials(item, path)
    if publisher == "openFDA":
        return parse_openfda(item, path)
    raise ValueError(f"Unsupported publisher: {publisher}")


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ok_items = [item for item in manifest if item.get("status") == "ok"]
    documents: list[dict] = []

    for item in ok_items:
        documents.extend(parse_item(item))

    with DOCUMENTS_PATH.open("w", encoding="utf-8") as handle:
        for doc in documents:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    summary = {
        "source_items": len(ok_items),
        "documents_created": len(documents),
        "topics": sorted({doc["topic"] for doc in documents}),
        "document_kinds": sorted({doc["document_kind"] for doc in documents}),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(documents)} normalized documents to {DOCUMENTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
