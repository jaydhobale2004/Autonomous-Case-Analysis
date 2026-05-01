from __future__ import annotations

from dataclasses import dataclass
from typing import List
from urllib.parse import quote_plus, urljoin

import requests
from bs4 import BeautifulSoup


class SearchError(RuntimeError):
    pass


@dataclass
class LegalResult:
    title: str
    url: str
    snippet: str
    source: str


class LegalSearchService:
    INDIA_SEARCH_URL   = "https://www.indiacode.nic.in/handle/123456789/1362/simple-search"
    GOVINFO_SEARCH_URL = "https://api.govinfo.gov/search"
    IRELAND_TOC_URL    = "https://www.irishstatutebook.ie/isbc/alphatoc.html"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }

    def __init__(self, govinfo_api_key: str | None = None) -> None:
        self.govinfo_api_key = govinfo_api_key or ""

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def search(self, query: str, jurisdiction: str, limit: int = 5) -> List[LegalResult]:
        if jurisdiction == "India":
            return self._search_india_code(query, limit=limit)
        if jurisdiction == "United States":
            return self._search_govinfo(query, limit=limit)
        if jurisdiction == "Ireland":
            return self._search_ireland(query, limit=limit)

        # General — try all three, stop once we have enough results
        results: List[LegalResult] = []
        errors: List[str] = []
        for provider in (self._search_india_code, self._search_ireland, self._search_govinfo):
            try:
                remaining = max(2, limit - len(results))
                results.extend(provider(query, limit=remaining))
            except SearchError as exc:
                errors.append(str(exc))
            if len(results) >= limit:
                break
        if not results:
            raise SearchError(" | ".join(errors) or "No live legal results were found.")
        return results[:limit]

    # ------------------------------------------------------------------
    # India Code
    # ------------------------------------------------------------------

    def _search_india_code(self, query: str, limit: int) -> List[LegalResult]:
        try:
            response = requests.get(
                f"{self.INDIA_SEARCH_URL}?query={quote_plus(query)}",
                headers=self.HEADERS,
                timeout=20,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise SearchError("Unable to reach India Code for live statute search.") from exc

        soup = BeautifulSoup(response.text, "html.parser")
        results: List[LegalResult] = []
        table = soup.find("table")
        if not table:
            return [LegalResult(
                title="India Code live search",
                url=response.url,
                snippet="No direct statute table was returned. Review the live India Code search page for this question.",
                source="indiacode.nic.in",
            )]

        for row in table.find_all("tr")[1:]:
            cells = row.find_all("td")
            if len(cells) < 4:
                continue
            title      = " ".join(cells[2].get_text(" ", strip=True).split())
            act_date   = " ".join(cells[0].get_text(" ", strip=True).split())
            act_number = " ".join(cells[1].get_text(" ", strip=True).split())
            link = cells[3].find("a", href=True)
            if not title or not link:
                continue
            results.append(LegalResult(
                title=title,
                url=urljoin("https://www.indiacode.nic.in", link["href"]),
                snippet=f"India Code match. Enactment date: {act_date}. Act number: {act_number}.",
                source="indiacode.nic.in",
            ))
            if len(results) >= limit:
                break

        if not results:
            return [LegalResult(
                title="India Code live search",
                url=response.url,
                snippet="No direct statute rows were detected. Review the live India Code search page for this question.",
                source="indiacode.nic.in",
            )]
        return results

    # ------------------------------------------------------------------
    # GovInfo (United States)
    # ------------------------------------------------------------------

    def _search_govinfo(self, query: str, limit: int) -> List[LegalResult]:
        if not self.govinfo_api_key:
            raise SearchError(
                "GovInfo API key missing. Get a free key at govinfo.gov/api-signup "
                "and paste it into the sidebar under 'GovInfo API Key'."
            )

        payload = {
            "query": f"{query} collection:USCODE",
            "pageSize": str(limit),
            "offsetMark": "*",
            "sorts": [{"field": "score", "sortOrder": "DESC"}],
        }

        try:
            response = requests.post(
                self.GOVINFO_SEARCH_URL,
                json=payload,
                params={"api_key": self.govinfo_api_key},
                headers=self.HEADERS,
                timeout=20,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise SearchError("Unable to reach GovInfo for live statute search.") from exc

        data = response.json()
        results: List[LegalResult] = []
        for item in data.get("results", []):
            title = item.get("title", "").strip()
            if not title:
                continue
            results.append(LegalResult(
                title=title,
                url=item.get("resultLink") or item.get("download", {}).get("pdfLink") or "",
                snippet=(
                    f"GovInfo result from {item.get('collectionCode', 'USCODE')} issued on "
                    f"{item.get('dateIssued', 'unknown date')}."
                ),
                source="govinfo.gov",
            ))

        if not results:
            raise SearchError("No GovInfo matches were found for this query.")
        return results

    # ------------------------------------------------------------------
    # Irish Statute Book  (alphabetical TOC + keyword filter)
    # ------------------------------------------------------------------

    def _search_ireland(self, query: str, limit: int) -> List[LegalResult]:
        import re

        try:
            response = requests.get(
                self.IRELAND_TOC_URL,
                headers=self.HEADERS,
                timeout=20,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise SearchError("Unable to reach Irish Statute Book for live statute search.") from exc

        soup = BeautifulSoup(response.text, "html.parser")

        # Build keyword set from query (skip short stop-words)
        keywords = [w.lower() for w in query.split() if len(w) > 3]

        results: List[LegalResult] = []
        seen: set[str] = set()

        for a in soup.find_all("a", href=True):
            title = " ".join(a.get_text(" ", strip=True).split()).rstrip(".")
            if not title or len(title) < 6:
                continue

            title_lower = title.lower()
            if not any(kw in title_lower for kw in keywords):
                continue

            href: str = a["href"]
            # href looks like /../isbc/1996.html#a31_1996 — extract year & act number
            m = re.search(r"a(\d+)_(\d+)", href)
            if not m:
                continue
            act_num, year = int(m.group(1)), m.group(2)
            full_url = f"https://www.irishstatutebook.ie/eli/{year}/act/{act_num}/enacted/en/html"

            if full_url in seen:
                continue
            seen.add(full_url)

            results.append(LegalResult(
                title=title,
                url=full_url,
                snippet=f"Irish statute enacted in {year}. Act No. {act_num} of {year}. Source: Irish Statute Book (irishstatutebook.ie).",
                source="irishstatutebook.ie",
            ))
            if len(results) >= limit:
                break

        if not results:
            return [LegalResult(
                title="Irish Statute Book",
                url="https://www.irishstatutebook.ie/isbc/alphatoc.html",
                snippet=f"No acts matched '{query}' in the Irish Statute Book. Browse the full alphabetical list at the link above.",
                source="irishstatutebook.ie",
            )]
        return results
