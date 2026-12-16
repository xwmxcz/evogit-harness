"""Zero-dependency Web Fetch, Deep-Research Search, and Dataset Profiler with SSRF Guard.

Covers AIHT 2027 Topic 4.3 General Task categories:
- Information Retrieval & Deep Research (`web_search`, `web_fetch`)
- Data Analysis (`inspect_dataset` for CSV/TSV/JSON/JSONL)
"""

from __future__ import annotations

import csv
import gzip
import ipaddress
import json
import os
import re
import socket
import statistics
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


_IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "iframe"})
_BLOCK_TAGS = frozenset({"p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3", "h4"})


class HTMLToMarkdownExtractor(HTMLParser):
    """Lightweight DOM-to-Markdown distiller stripping scripts/ads and extracting citations."""

    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._current_href: str | None = None
        self._link_text: list[str] = []
        self.links: list[dict[str, str]] = []
        self.title: str = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _IGNORED_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = dict(attrs)
        if t == "title":
            self._in_title = True
        elif t in ("h1", "h2", "h3", "h4"):
            level = int(t[1])
            self._chunks.append(f"\n\n{'#' * level} ")
        elif t == "li":
            self._chunks.append("\n- ")
        elif t in ("p", "div", "section", "article", "tr", "br"):
            self._chunks.append("\n")
        elif t in ("code", "pre"):
            self._chunks.append("`")
        elif t == "a":
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith(("javascript:", "mailto:", "#")):
                self._current_href = urllib.parse.urljoin(self.base_url, href) if self.base_url else href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _IGNORED_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if t == "title":
            self._in_title = False
        elif t in ("code", "pre"):
            self._chunks.append("`")
        elif t == "a" and self._current_href:
            label = " ".join("".join(self._link_text).split())
            if label and len(self.links) < 25:
                self.links.append({"text": label[:80], "url": self._current_href})
            self._current_href = None
            self._link_text = []
        elif t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data.strip()
            return
        if self._current_href is not None:
            self._link_text.append(data)
        self._chunks.append(data)

    def get_markdown(self) -> str:
        raw = "".join(self._chunks)
        # Collapse excessive blank lines and horizontal whitespace
        lines = [" ".join(ln.split()) for ln in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln)
        body = "\n".join(cleaned).strip()
        if self.title:
            return f"# {self.title}\n\n{body}".strip()
        return body


def is_safe_public_url(url: str, *, allow_private_network: bool = False) -> tuple[bool, str]:
    """Validate URL scheme and block private/loopback/cloud-metadata SSRF targets."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported URL scheme '{parsed.scheme}' (only http/https allowed)."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in URL."

    if allow_private_network:
        return True, "ok"

    if host in ("localhost", "0.0.0.0") or host.endswith(".local") or host.endswith(".internal"):
        return False, f"Blocked private/local hostname '{host}' by SSRF guard."

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for '{host}': {exc}"

    for info in infos:
        addr_str = info[4][0]
        try:
            ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
        ):
            return False, f"Blocked non-public IP '{ip}' for host '{host}' by SSRF guard."
    return True, "ok"


def fetch_web_document(
    url: str,
    *,
    max_chars: int = 5000,
    char_offset: int = 0,
    timeout_sec: float = 15.0,
    allow_private_network: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Fetch a web page or API JSON document and convert it to clean readable text."""
    safe, reason = is_safe_public_url(url, allow_private_network=allow_private_network)
    if not safe:
        return False, reason, {}

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "EvoGit-Harness-ResearchBot/1.0 (+https://github.com/xwmxcz/evogit-harness)",
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
            "Accept-Encoding": "gzip",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            cenc = (resp.headers.get("Content-Encoding") or "").lower()
            raw_bytes = resp.read(2_000_000)  # Cap at 2 MB download
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return False, f"Fetch error for '{url}': {exc}", {}

    if "gzip" in cenc:
        try:
            raw_bytes = gzip.decompress(raw_bytes)
        except Exception:
            pass

    charset_match = re.search(r"charset=([\w\-]+)", ctype)
    encoding = charset_match.group(1) if charset_match else "utf-8"
    try:
        decoded = raw_bytes.decode(encoding, errors="replace")
    except LookupError:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    links: list[dict[str, str]] = []
    if "html" in ctype or "<html" in decoded[:400].lower():
        extractor = HTMLToMarkdownExtractor(base_url=url)
        extractor.feed(decoded)
        full_text = extractor.get_markdown()
        links = extractor.links[:15]
    elif "json" in ctype:
        try:
            obj = json.loads(decoded)
            full_text = json.dumps(obj, ensure_ascii=False, indent=2)
        except Exception:
            full_text = decoded
    else:
        full_text = decoded.strip()

    total_len = len(full_text)
    start = max(0, min(total_len, char_offset))
    end = min(total_len, start + max(500, max_chars))
    window = full_text[start:end]

    header = f"URL: {url}\nChars: {start}..{end} of {total_len}"
    if end < total_len:
        header += f" (more available -> call web_fetch with char_offset={end})"
    out = f"{header}\n\n{window}"
    if links and start == 0:
        link_lines = "\n".join(f"- [{lk['text']}]({lk['url']})" for lk in links[:10])
        out += f"\n\n## Outbound Citations\n{link_lines}"

    return True, out, {"total_chars": total_len, "links_count": len(links)}


def search_public_knowledge(
    query: str,
    *,
    max_results: int = 5,
    timeout_sec: float = 12.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Multi-source public search (Custom Search API -> DuckDuckGo Lite -> Wikipedia + GitHub)."""
    q = query.strip()
    if not q:
        return False, "Search query cannot be empty.", {}
    limit = max(1, min(10, max_results))
    results: list[dict[str, str]] = []

    # 1. Optional configured Tavily / Custom JSON Search endpoint
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=json.dumps({"api_key": tavily_key, "query": q, "max_results": limit}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                data = json.loads(r.read().decode("utf-8"))
                for item in data.get("results", [])[:limit]:
                    results.append(
                        {
                            "source": "web",
                            "title": str(item.get("title", "")),
                            "url": str(item.get("url", "")),
                            "snippet": str(item.get("content", ""))[:240],
                        }
                    )
        except Exception:
            pass

    # 2. Zero-key Wikipedia Encyclopedia Search (Chinese or English auto-selected)
    if len(results) < limit:
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in q)
        wiki_host = "zh.wikipedia.org" if has_cjk else "en.wikipedia.org"
        wiki_url = (
            f"https://{wiki_host}/w/api.php?action=query&list=search&format=json&utf8=1"
            f"&srlimit={limit}&srsearch={urllib.parse.quote(q)}"
        )
        try:
            req = urllib.request.Request(
                wiki_url,
                headers={"User-Agent": "EvoGit-Harness-ResearchBot/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                wdata = json.loads(r.read().decode("utf-8"))
                for hit in wdata.get("query", {}).get("search", [])[:limit]:
                    title = str(hit.get("title", ""))
                    raw_snip = re.sub(r"<[^>]+>", "", str(hit.get("snippet", "")))
                    results.append(
                        {
                            "source": "wikipedia",
                            "title": title,
                            "url": f"https://{wiki_host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                            "snippet": raw_snip[:240],
                        }
                    )
        except Exception:
            pass

    # 3. Zero-key GitHub Open-Source Repository Search for technical / code queries
    if len(results) < limit:
        gh_url = (
            f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}"
            f"&sort=stars&order=desc&per_page={min(3, limit)}"
        )
        try:
            req = urllib.request.Request(
                gh_url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "EvoGit-Harness-ResearchBot/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                gdata = json.loads(r.read().decode("utf-8"))
                for repo in gdata.get("items", [])[:3]:
                    results.append(
                        {
                            "source": "github",
                            "title": f"{repo.get('full_name')} (★{repo.get('stargazers_count')})",
                            "url": str(repo.get("html_url", "")),
                            "snippet": str(repo.get("description") or "")[:220],
                        }
                    )
        except Exception:
            pass

    if not results:
        return True, f"No public search hits returned for '{q}'. Try refining keywords or using web_fetch on a known URL.", {"hits": 0}

    deduped = results[:limit]
    formatted = "\n\n".join(
        f"[{idx + 1}] ({r['source']}) {r['title']}\n    URL: {r['url']}\n    Snippet: {r['snippet']}"
        for idx, r in enumerate(deduped)
    )
    return True, f"Search Results for '{q}':\n\n{formatted}", {"hits": len(deduped)}


def profile_tabular_dataset(file_path: Path, sample_rows: int = 5) -> tuple[bool, str, dict[str, Any]]:
    """Fast statistical & schema profiler for CSV, TSV, JSON, and JSONL datasets."""
    if not file_path.is_file():
        return False, f"Dataset file not found: {file_path.name}", {}

    suffix = file_path.suffix.lower()
    rows: list[dict[str, Any]] = []

    try:
        if suffix in (".csv", ".tsv"):
            delim = "\t" if suffix == ".tsv" else ","
            with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f, delimiter=delim)
                for idx, r in enumerate(reader):
                    if idx >= 10_000:
                        break
                    rows.append(dict(r))
        elif suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8", errors="replace") as f:
                for idx, line in enumerate(f):
                    if idx >= 10_000:
                        break
                    if line.strip():
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
        elif suffix == ".json":
            raw = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, list):
                rows = [r for r in raw[:10_000] if isinstance(r, dict)]
            elif isinstance(raw, dict):
                return True, f"JSON Object keys ({len(raw)}): {list(raw.keys())[:30]}", {"rows": 1}
        else:
            return False, f"Unsupported dataset extension '{suffix}' (use .csv, .tsv, .json, .jsonl).", {}
    except Exception as exc:
        return False, f"Failed to parse dataset '{file_path.name}': {exc}", {}

    if not rows:
        return True, f"Dataset '{file_path.name}' contains 0 tabular records.", {"rows": 0}

    columns = list(rows[0].keys())
    col_summaries: list[str] = []
    for col in columns[:30]:
        vals = [r.get(col) for r in rows]
        missing = sum(1 for v in vals if v is None or str(v).strip() == "")
        nums: list[float] = []
        for v in vals:
            if v is None or str(v).strip() == "" or isinstance(v, bool):
                continue
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                pass
        non_empty = len(rows) - missing
        if non_empty > 0 and len(nums) >= int(0.8 * non_empty):
            mean_v = statistics.mean(nums)
            col_summaries.append(
                f"  - {col} [numeric]: non_null={non_empty}/{len(rows)}, "
                f"min={min(nums):.4g}, max={max(nums):.4g}, mean={mean_v:.4g}"
            )
        else:
            distinct = len({str(v) for v in vals if v is not None and str(v).strip() != ""})
            col_summaries.append(
                f"  - {col} [categorical/text]: non_null={non_empty}/{len(rows)}, distinct={distinct}"
            )

    sample_str = json.dumps(rows[: max(1, min(10, sample_rows))], ensure_ascii=False, indent=2)
    report = (
        f"Dataset Profile: {file_path.name}\n"
        f"Rows Profiled: {len(rows)} | Columns ({len(columns)}): {columns}\n"
        f"Column Summary:\n" + "\n".join(col_summaries) + f"\n\nSample Rows:\n{sample_str[:1800]}"
    )
    return True, report, {"rows": len(rows), "columns": len(columns)}
