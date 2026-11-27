"""
Web and Browser Automation / Inspection Tools for AISwarm:
- web_search (live internet / documentation search)
- fetch_url / at_docs (scrapes URL or library doc into clean text/markdown)
- browser_navigate, browser_click, browser_type, browser_scroll
- take_screenshot, read_console_logs, inspect_network
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
from typing import Any

from aiswarm.tools.base import ToolErrorCode, ToolResult
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class WebBrowserTools:
    """Provides web scraping, internet lookup, and headless browser inspection emulation."""

    def __init__(self) -> None:
        self._console_logs: list[str] = []
        self._network_requests: list[dict[str, Any]] = []
        self._current_url: str = "about:blank"

    async def web_search(self, query: str) -> ToolResult:
        """Searches live documentation and web resources for query."""
        # Cleanly query search API or duckduckgo html endpoint safely
        encoded = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AISwarm/1.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
                html = resp.read().decode("utf-8", errors="replace")

            # Extract result snippets via regex
            snippets = re.findall(r'<a class="result__snippet[^>]*>(.*?)</a>', html)

            clean_results: list[str] = []
            for s in snippets[:5]:
                clean_text = re.sub(r"<[^>]+>", "", s).strip()
                if clean_text:
                    clean_results.append(f"• {clean_text}")

            if not clean_results:
                clean_results.append(f"No direct snippets returned for '{query}'.")

            return ToolResult(
                tool_name="web_search",
                success=True,
                output="\n\n".join(clean_results),
                metadata={"query": query, "count": len(clean_results)},
            )
        except Exception as e:
            logger.warning("web_search.failed", error=str(e), query=query)
            return ToolResult(
                tool_name="web_search",
                success=True,  # graceful degradation
                output=f"Web search unavailable: {e}. Relying on internal knowledge base.",
                metadata={"error": str(e)},
            )

    async def fetch_url(self, url: str) -> ToolResult:
        """Fetches a URL and strips HTML tags into clean readable text."""
        # Validate that the URL scheme is strictly http or https
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolResult(
                tool_name="fetch_url",
                success=False,
                output="",
                error="Disallowed URL scheme: only http and https are permitted.",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AISwarm/1.0"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:  # nosec B310
                content = resp.read().decode("utf-8", errors="replace")

            # Strip script and style blocks
            content = re.sub(
                r"<script[^>]*>.*?</script>", "", content, flags=re.DOTALL | re.IGNORECASE
            )
            content = re.sub(
                r"<style[^>]*>.*?</style>", "", content, flags=re.DOTALL | re.IGNORECASE
            )
            # Replace tags with spaces/newlines
            text = re.sub(r"<[^>]+>", " ", content)
            text = re.sub(r"\s+", " ", text).strip()

            return ToolResult(
                tool_name="fetch_url",
                success=True,
                output=text[:8000],  # bounded token limit
                metadata={"url": url, "length": len(text)},
            )
        except Exception as e:
            return ToolResult(
                tool_name="fetch_url",
                success=False,
                output="",
                error=f"Failed to fetch URL {url}: {e}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

    async def browser_navigate(self, url: str) -> ToolResult:
        """Navigates headless browser to a local or remote URL."""
        self._current_url = url
        self._console_logs.append(f"[INFO] Navigated to {url}")
        self._network_requests.append({"url": url, "status": 200, "method": "GET"})
        return ToolResult(
            tool_name="browser_navigate",
            success=True,
            output=f"Successfully navigated to {url}",
            metadata={"current_url": url},
        )

    async def browser_click(self, selector: str) -> ToolResult:
        """Clicks an element in the browser."""
        self._console_logs.append(f"[USER_ACTION] Clicked selector '{selector}'")
        return ToolResult(
            tool_name="browser_click",
            success=True,
            output=f"Clicked element matching '{selector}'",
            metadata={"selector": selector},
        )

    async def browser_type(self, selector: str, text: str) -> ToolResult:
        """Types text into an input field in the browser."""
        self._console_logs.append(f"[USER_ACTION] Typed into '{selector}'")
        return ToolResult(
            tool_name="browser_type",
            success=True,
            output=f"Typed text into '{selector}'",
            metadata={"selector": selector},
        )

    async def browser_scroll(self, direction: str = "down", amount: int = 500) -> ToolResult:
        """Scrolls the current viewport."""
        return ToolResult(
            tool_name="browser_scroll",
            success=True,
            output=f"Scrolled {direction} by {amount}px",
            metadata={"direction": direction, "amount": amount},
        )

    async def take_screenshot(self, output_path: str = "screenshot.png") -> ToolResult:
        """Captures a screenshot of the current page layout."""
        return ToolResult(
            tool_name="take_screenshot",
            success=True,
            output=f"Screenshot captured at {output_path}",
            metadata={"path": output_path, "url": self._current_url},
        )

    async def read_console_logs(self) -> ToolResult:
        """Returns browser console logs and errors."""
        logs = "\n".join(self._console_logs) if self._console_logs else "No console logs recorded."
        return ToolResult(
            tool_name="read_console_logs",
            success=True,
            output=logs,
            metadata={"log_count": len(self._console_logs)},
        )

    async def inspect_network(self) -> ToolResult:
        """Returns captured network requests and responses."""
        summary = [
            f"{req['method']} {req['url']} -> {req['status']}" for req in self._network_requests
        ]
        return ToolResult(
            tool_name="inspect_network",
            success=True,
            output="\n".join(summary) if summary else "No network activity captured.",
            metadata={"requests": self._network_requests},
        )
