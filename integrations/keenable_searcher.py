import asyncio
import logging
import os
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEYED_SEARCH_URL = "https://api.keenable.ai/v1/search"
APP_TITLE = "metac-bot-template"


class KeenableSearcher:
    """Keyless web search via Keenable. Optional KEENABLE_API_KEY raises limits."""

    def __init__(
        self,
        api_key: str | None = None,
        max_results: int = 10,
        timeout_seconds: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key or os.getenv("KEENABLE_API_KEY") or "").strip() or None
        self.max_results = max(1, min(max_results, 50))
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, max_retries)

    async def invoke(self, query: str) -> str:
        return await asyncio.to_thread(self.get_formatted_results, query)

    async def invoke_multi(
        self,
        queries: list[str],
        max_results_per_query: int = 6,
        max_total_results: int = 12,
        max_snippet_chars: int = 1800,
    ) -> str:
        return await asyncio.to_thread(
            self.search_multi,
            queries,
            max_results_per_query,
            max_total_results,
            max_snippet_chars,
        )

    def get_formatted_results(self, query: str) -> str:
        results = self._search(query)
        if not results:
            return "No Keenable search results found."
        return self._format_results(results)

    def search_multi(
        self,
        queries: list[str],
        max_results_per_query: int = 6,
        max_total_results: int = 12,
        max_snippet_chars: int = 1800,
    ) -> str:
        clean_queries: list[str] = []
        seen_queries: set[str] = set()
        for q in queries:
            stripped = (q or "").strip()
            norm = stripped.lower()
            if stripped and norm not in seen_queries:
                seen_queries.add(norm)
                clean_queries.append(stripped)

        if not clean_queries:
            return "No Keenable search results found."

        per_query_results: list[list[dict[str, Any]]] = []
        executed_queries: list[str] = []

        for q in clean_queries:
            executed_queries.append(q)
            try:
                items = self._search(q, max_results=max_results_per_query)
            except Exception as e:
                logger.warning(f"Keenable search query failed ({q!r}): {type(e).__name__}: {e}")
                continue
            if items:
                per_query_results.append(items)

        deduped_results: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        max_len = max((len(items) for items in per_query_results), default=0)
        for idx in range(max_len):
            for items in per_query_results:
                if idx >= len(items):
                    continue
                item = items[idx]
                url = (item.get("url") or "").strip()
                norm_url = url.rstrip("/").lower()
                if not norm_url or norm_url in seen_urls:
                    continue
                seen_urls.add(norm_url)
                deduped_results.append(item)
                if len(deduped_results) >= max_total_results:
                    break
            if len(deduped_results) >= max_total_results:
                break

        header_lines = ["Search queries run:"] + [f"- {q}" for q in executed_queries]
        header = "\n".join(header_lines)
        if not deduped_results:
            return f"{header}\n\nNo Keenable search results found."
        return f"{header}\n\n{self._format_results(deduped_results, max_snippet_chars=max_snippet_chars)}"

    @staticmethod
    def _format_results(
        results: list[dict[str, Any]],
        max_snippet_chars: int | None = None,
    ) -> str:
        lines: list[str] = []
        for rank, item in enumerate(results, start=1):
            title = item.get("title") or item.get("url") or "Untitled"
            url = (item.get("url") or "").strip()
            snippet = (item.get("description") or item.get("snippet") or "").strip()
            if max_snippet_chars is not None and len(snippet) > max_snippet_chars:
                snippet = snippet[:max_snippet_chars].rstrip() + "..."
            lines.append(f"{rank}. {title}\n   {url}\n   {snippet}".rstrip())
        return "\n\n".join(lines)

    def _search(self, query: str, max_results: int | None = None) -> list[dict[str, Any]]:
        url = KEYED_SEARCH_URL if self.api_key else PUBLIC_SEARCH_URL
        limit = self.max_results if max_results is None else max(1, min(max_results, 50))
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Keenable-Title": APP_TITLE,
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        payload = {"query": query, "max_results": limit}

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                if response.status_code in (429,) or response.status_code >= 500:
                    last_err = RuntimeError(
                        f"Keenable HTTP {response.status_code}: {response.text[:200]}"
                    )
                    if attempt < self.max_retries - 1:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    response.raise_for_status()
                response.raise_for_status()
                body = response.json()
                return [item for item in body.get("results", []) if item.get("url")]
            except (requests.RequestException, ValueError) as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise

        if last_err is not None:
            raise last_err
        return []
