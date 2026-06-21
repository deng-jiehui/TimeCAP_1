from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any

try:
    from .common import REPO_ROOT, compact_text, ensure_dir
except ImportError:
    from common import REPO_ROOT, compact_text, ensure_dir


DEFAULT_TOOL_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_react_tools"
)
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) TimeCAP-FNSPID-Research/1.0"
)
SEARCH_ENDPOINT = "https://duckduckgo.com/html/"
LOW_QUALITY_ARTICLE_PATTERNS = (
    "cf_chl_opt",
    "checking your browser before accessing",
    "checking if the site connection is secure",
    "this headline only article is a sample of real-time intelligence",
    "headline only article is a sample",
    "never miss a trade again with the fastest news alerts",
    "upgrade to benzinga pro",
    "join benzinga edge",
    "get the latest stock news and headlines to help you",
    "stock news and headlines to help you in your trading and investing decisions",
    "want the fastest, most accurate stock market intelligence",
    "want exclusive stories originated by benzinga reporters",
    "the most trusted brand in stock market news",
    "active my free trial",
    "create a watchlist free",
    "get instant access to exclusive stock lists",
    "2 months of ibd digital",
    "learn how you can make more money with ibd",
    "yahoo finance is not a broker-dealer",
    "sign in to view your mail",
    "please enable javascript",
    "access denied",
    "just a moment",
    "temporarily unavailable",
)
BOILERPLATE_PARAGRAPH_PATTERNS = (
    r"\bsubscribe\b",
    r"\bsign\s+up\b",
    r"\bsign\s+in\b",
    r"\blog\s+in\b",
    r"\bcookie(s)?\b",
    r"\badvertisement\b",
    r"\bsponsored\b",
    r"\bprivacy policy\b",
    r"\bterms of (use|service)\b",
    r"\ball rights reserved\b",
    r"\bclick here\b",
    r"\bread more\b",
    r"\bbenzinga pro\b",
    r"\bupgrade to\b",
    r"\bjoin benzinga\b",
    r"\bdownload the app\b",
    r"\bfollow us on\b",
    r"\bshare this article\b",
    r"\bmarket news and data\b",
    r"\bpowered by\b",
    r"\bfree trial\b",
    r"\bmy free trial\b",
    r"\bcreate a watchlist free\b",
    r"\bexclusive stock lists\b",
    r"\bibd digital\b",
    r"\binvesting tools\b",
    r"\bplease enable javascript\b",
    r"\bcloudflare\b",
    r"\bcf_chl_opt\b",
    r"\bjust a moment\b",
)
BOILERPLATE_TAIL_PATTERNS = (
    "A newsletter built for market enthusiasts by market enthusiasts.",
    "Top stories, top movers, and trade ideas delivered to your inbox",
    "Trade confidently with insights and alerts from analyst ratings",
    "Join Benzinga Edge and unlock all the major upgrades",
    "Never miss a trade again with the fastest news alerts",
    "Get the latest stock news and headlines",
    "This headline only article is a sample of real-time intelligence",
    "Upgrade to Benzinga Pro",
    "Want the fastest, most accurate stock market intelligence?",
    "Want EXCLUSIVE stories originated by Benzinga reporters?",
    "The most trusted brand in stock market news",
    "Active My Free Trial",
    "Create a Watchlist FREE",
    "Get instant access to exclusive stock lists",
    "Get market updates, educational videos, webinars, and stock analysis.",
)
FATAL_ARTICLE_QUALITY_FLAGS = {
    "anti_bot_challenge",
    "blocked_or_javascript_required",
    "boilerplate_or_paywall",
    "empty_text",
    "headline_only_article",
    "marketing_only",
    "paywalled_excerpt",
    "video_or_nonarticle_page",
}
TITLE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "says",
    "the",
    "to",
    "with",
}
PUBLISHED_DATE_META_NAMES = {
    "article:published_time",
    "book:release_date",
    "citation_publication_date",
    "date",
    "datepublished",
    "dc.date",
    "dc.date.issued",
    "dcterms.created",
    "parsely-pub-date",
    "pub_date",
    "publishdate",
    "published-date",
    "sailthru.date",
}


def stable_key(kind: str, payload: Any) -> str:
    raw = json.dumps({"kind": kind, "payload": payload}, ensure_ascii=True, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:24]


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def strip_html(value: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|svg)\b.*?</\1>", " ", value or "")
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return compact_text(unescape(text), max_chars=20000)


def is_boilerplate_paragraph(text: str) -> bool:
    lower = (text or "").lower()
    if not lower:
        return True
    if re.fullmatch(r"[\W_0-9]+", lower):
        return True
    word_count = len(re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text or ""))
    if word_count < 5:
        return True
    for pattern in BOILERPLATE_PARAGRAPH_PATTERNS:
        if re.search(pattern, lower):
            return True
    return False


def strip_boilerplate_tail(text: str, max_chars: int = 4000) -> str:
    output = text or ""
    lower = output.lower()
    cut_at = None
    for pattern in BOILERPLATE_TAIL_PATTERNS:
        idx = lower.find(pattern.lower())
        if idx >= 0:
            cut_at = idx if cut_at is None else min(cut_at, idx)
    if cut_at is not None:
        output = output[:cut_at]
    return compact_text(output, max_chars=max_chars)


def normalized_paragraph_key(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def near_duplicate_paragraph(left: str, right: str) -> bool:
    if not left or not right or left == right:
        return left == right
    short, long = (left, right) if len(left) <= len(right) else (right, left)
    if len(short) >= 80 and short in long:
        return True
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if len(left_tokens) < 8 or len(right_tokens) < 8:
        return False
    overlap = len(left_tokens & right_tokens)
    return overlap / max(1, min(len(left_tokens), len(right_tokens))) >= 0.9


def clean_article_paragraphs(paragraphs: list[str]) -> tuple[list[str], list[str]]:
    cleaned = []
    keys: list[str] = []
    flags = []
    dropped = 0
    for paragraph in paragraphs:
        text = strip_boilerplate_tail(compact_text(paragraph, max_chars=4000))
        if is_boilerplate_paragraph(text):
            dropped += 1
            continue
        key = normalized_paragraph_key(text)
        duplicate_idx = None
        for idx, existing_key in enumerate(keys):
            if near_duplicate_paragraph(key, existing_key):
                duplicate_idx = idx
                break
        if duplicate_idx is not None:
            dropped += 1
            if len(key) > len(keys[duplicate_idx]):
                cleaned[duplicate_idx] = text
                keys[duplicate_idx] = key
            continue
        cleaned.append(text)
        keys.append(key)
    if dropped:
        flags.append(f"filtered_boilerplate_paragraphs:{dropped}")
    return cleaned, flags


def normalized_title_tokens(value: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", (value or "").lower())
        if len(token) > 1 and token not in TITLE_STOPWORDS
    }
    return tokens


def title_similarity(left: str, right: str) -> float:
    left_tokens = normalized_title_tokens(left)
    right_tokens = normalized_title_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    return max(overlap / len(left_tokens), overlap / len(right_tokens))


def iso_date_candidates(value: str) -> list[str]:
    matches: list[str] = []
    for year, month, day in re.findall(r"\b(20\d{2}|19\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])", value or ""):
        matches.append(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
    for month, day, year in re.findall(r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(20\d{2}|19\d{2})", value or ""):
        matches.append(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
    seen: set[str] = set()
    output = []
    for item in matches:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def date_ordinal(value: str) -> int | None:
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", value or "")
    if not match:
        return None
    return int(match.group(1)) * 10000 + int(match.group(2)) * 100 + int(match.group(3))


def parse_tag_attrs(tag: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z_:.-]+)\s*=\s*(['\"])(.*?)\2", tag or "", flags=re.S):
        attrs[match.group(1).lower()] = unescape(match.group(3)).strip()
    return attrs


def decode_duckduckgo_url(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    if url.startswith("/"):
        url = urllib.parse.urljoin("https://duckduckgo.com", url)
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        query = urllib.parse.parse_qs(parsed.query)
        target = query.get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return url


def request_text(
    url: str,
    timeout: float = 20.0,
    user_agent: str = DEFAULT_USER_AGENT,
    max_bytes: int = 2_000_000,
) -> dict[str, Any]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.8",
    }
    request = urllib.request.Request(url, headers=headers, method="GET")
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(max_bytes + 1)
            charset = response.headers.get_content_charset() or "utf-8"
            text = raw[:max_bytes].decode(charset, errors="replace")
            return {
                "ok": True,
                "url": url,
                "final_url": response.geturl(),
                "status": int(getattr(response, "status", 200)),
                "content_type": response.headers.get("Content-Type", ""),
                "truncated": len(raw) > max_bytes,
                "text": text,
                "elapsed_sec": round(time.time() - started, 4),
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", errors="replace") if exc.fp else ""
        return {
            "ok": False,
            "url": url,
            "final_url": url,
            "status": int(exc.code),
            "content_type": "",
            "truncated": False,
            "text": body,
            "elapsed_sec": round(time.time() - started, 4),
            "error": f"HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "url": url,
            "final_url": url,
            "status": 0,
            "content_type": "",
            "truncated": False,
            "text": "",
            "elapsed_sec": round(time.time() - started, 4),
            "error": str(exc),
        }


def parse_duckduckgo_results(html: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for match in re.finditer(r"(?is)<a\b([^>]*?)>(.*?)</a>", html or ""):
        attrs = parse_tag_attrs(match.group(1))
        class_name = attrs.get("class", "")
        if "result__a" not in class_name and "result-link" not in class_name:
            continue
        url = decode_duckduckgo_url(attrs.get("href", ""))
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        title = strip_html(match.group(2))
        if not title:
            continue
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": "", "source": "duckduckgo_html"})
        if len(results) >= max_results:
            break
    return results


def search_web(
    query: str,
    max_results: int = 5,
    cache_root: Path = DEFAULT_TOOL_CACHE_ROOT,
    mode: str = "online",
    timeout: float = 20.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, Any]:
    query = compact_text(query, max_chars=500)
    cache_path = cache_root / "search" / f"{stable_key('search', {'q': query, 'k': max_results})}.json"
    cached = read_json(cache_path)
    if mode != "refresh" and cached is not None:
        cached["cache_status"] = "hit"
        return cached
    if mode == "cached":
        return {
            "ok": False,
            "cache_status": "miss",
            "query": query,
            "results": [],
            "error": f"missing cached search: {cache_path}",
        }

    url = SEARCH_ENDPOINT + "?" + urllib.parse.urlencode({"q": query})
    response = request_text(url, timeout=timeout, user_agent=user_agent)
    results = parse_duckduckgo_results(response.get("text", ""), max_results=max_results) if response["ok"] else []
    payload = {
        "ok": bool(results),
        "cache_status": "refresh" if cached is not None else "new",
        "query": query,
        "search_url": url,
        "results": results,
        "status": response.get("status", 0),
        "error": "" if results else response.get("error", "no search results parsed"),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(cache_path, payload)
    return payload


def fetch_url(
    url: str,
    cache_root: Path = DEFAULT_TOOL_CACHE_ROOT,
    mode: str = "online",
    timeout: float = 20.0,
    user_agent: str = DEFAULT_USER_AGENT,
    max_bytes: int = 2_000_000,
) -> dict[str, Any]:
    url = (url or "").strip()
    cache_path = cache_root / "fetch" / f"{stable_key('fetch', {'url': url})}.json"
    cached = read_json(cache_path)
    if mode != "refresh" and cached is not None:
        cached["cache_status"] = "hit"
        return cached
    if mode == "cached":
        return {
            "ok": False,
            "cache_status": "miss",
            "url": url,
            "final_url": url,
            "status": 0,
            "content_type": "",
            "text": "",
            "error": f"missing cached fetch: {cache_path}",
        }
    if not url.startswith(("http://", "https://")):
        return {
            "ok": False,
            "cache_status": "invalid",
            "url": url,
            "final_url": url,
            "status": 0,
            "content_type": "",
            "text": "",
            "error": "invalid url",
        }

    payload = request_text(url, timeout=timeout, user_agent=user_agent, max_bytes=max_bytes)
    payload["cache_status"] = "refresh" if cached is not None else "new"
    payload["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(cache_path, payload)
    return payload


def extract_meta_content(html: str, names: set[str]) -> str:
    for match in re.finditer(r"(?is)<meta\b([^>]*?)>", html or ""):
        attrs = parse_tag_attrs(match.group(1))
        key = (attrs.get("name") or attrs.get("property") or "").lower()
        if key in names and attrs.get("content"):
            return compact_text(attrs["content"], max_chars=1000)
    return ""


def extract_published_dates(html: str) -> list[str]:
    dates: list[str] = []
    for match in re.finditer(r"(?is)<meta\b([^>]*?)>", html or ""):
        attrs = parse_tag_attrs(match.group(1))
        key = (attrs.get("name") or attrs.get("property") or attrs.get("itemprop") or "").lower()
        if key in PUBLISHED_DATE_META_NAMES and attrs.get("content"):
            dates.extend(iso_date_candidates(attrs["content"]))
    for match in re.finditer(r"(?is)<time\b([^>]*?)>", html or ""):
        attrs = parse_tag_attrs(match.group(1))
        if attrs.get("datetime"):
            dates.extend(iso_date_candidates(attrs["datetime"]))
    for match in re.finditer(r'(?is)"datePublished"\s*:\s*"([^"]+)"', html or ""):
        dates.extend(iso_date_candidates(match.group(1)))
    seen: set[str] = set()
    output = []
    for item in dates:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def decode_json_string(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw.replace(r"\/", "/").replace(r"\"", '"').replace(r"\n", "\n").replace(r"\r", "\n")


def iter_json_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_json_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_json_dicts(child)


def extract_structured_article(html: str) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for match in re.finditer(r"(?is)<script\b([^>]*?)>(.*?)</script>", html or ""):
        attrs = parse_tag_attrs(match.group(1))
        if "ld+json" not in attrs.get("type", "").lower():
            continue
        raw = compact_text(unescape(match.group(2)), max_chars=500000)
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for item in iter_json_dicts(payload):
            body = item.get("articleBody")
            if not isinstance(body, str) or len(body.strip()) < 80:
                continue
            candidates.append(
                {
                    "text": body,
                    "title": str(item.get("headline") or item.get("name") or ""),
                    "description": str(item.get("description") or ""),
                    "published_date": str(item.get("datePublished") or ""),
                }
            )
    for match in re.finditer(r'(?is)"articleBody"\s*:\s*"((?:\\.|[^"\\])*)"', html or ""):
        body = decode_json_string(match.group(1))
        if len(body.strip()) >= 80:
            candidates.append({"text": body, "title": "", "description": "", "published_date": ""})
    if not candidates:
        return {}
    best = max(candidates, key=lambda item: len(item.get("text", "")))
    return {
        "text": compact_text(unescape(strip_html(best.get("text", ""))), max_chars=30000),
        "title": compact_text(unescape(strip_html(best.get("title", ""))), max_chars=1000),
        "description": compact_text(unescape(strip_html(best.get("description", ""))), max_chars=1000),
        "published_date": compact_text(best.get("published_date", ""), max_chars=100),
    }


def html_quality_flags(html: str, url: str = "") -> list[str]:
    lower = (html or "").lower()
    flags = []
    if "this headline only article is a sample of real-time intelligence" in lower:
        flags.append("headline_only_article")
    if "investors-paywall-excerpt" in lower or 'id="encryptedcontent"' in lower:
        flags.append("paywalled_excerpt")
    url_lower = (url or "").lower()
    if "investors.com" in url_lower and "/videos/" in url_lower:
        flags.append("video_or_nonarticle_page")
    return flags


def strip_future_dated_sidebar_tail(text: str, published_date: str) -> str:
    published_ord = date_ordinal(published_date)
    if published_ord is None:
        return text
    cut_at = None
    for match in re.finditer(r"\b(0?[1-9]|1[0-2])/([0-2]?\d|3[01])/(20\d{2}|19\d{2})\b", text or ""):
        year = int(match.group(3))
        if year * 10000 > published_ord + 10000:
            cut_at = match.start() if cut_at is None else min(cut_at, match.start())
    if cut_at is None:
        return text
    return compact_text(text[:cut_at], max_chars=4000)


def description_redundant(description: str, text: str) -> bool:
    desc_key = normalized_paragraph_key(description)
    text_key = normalized_paragraph_key(text[:1200])
    if not desc_key or not text_key:
        return False
    if desc_key in text_key:
        return True
    desc_tokens = set(desc_key.split())
    text_tokens = set(text_key.split())
    if len(desc_tokens) < 8:
        return False
    return len(desc_tokens & text_tokens) / len(desc_tokens) >= 0.9


def article_quality_flags(text: str) -> list[str]:
    lower = (text or "").lower()
    flags = []
    for pattern in LOW_QUALITY_ARTICLE_PATTERNS:
        if pattern in lower:
            flags.append("boilerplate_or_paywall")
            break
    marketing_hits = sum(1 for pattern in LOW_QUALITY_ARTICLE_PATTERNS if pattern in lower)
    if marketing_hits >= 2:
        flags.append("marketing_only")
    if "cf_chl_opt" in lower or "cloudflare" in lower and "just a moment" in lower:
        flags.append("anti_bot_challenge")
    if "access denied" in lower or "please enable javascript" in lower:
        flags.append("blocked_or_javascript_required")
    word_count = len(re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text or ""))
    if 0 < word_count < 40:
        flags.append("too_short")
    if word_count == 0:
        flags.append("empty_text")
    return flags


def extract_article_text(html: str, url: str = "", max_chars: int = 6000) -> dict[str, Any]:
    html = html or ""
    title_match = re.search(r"(?is)<title\b[^>]*>(.*?)</title>", html)
    title = strip_html(title_match.group(1)) if title_match else ""
    description = extract_meta_content(html, {"description", "og:description", "twitter:description"})
    published_date_candidates = extract_published_dates(html)
    structured = extract_structured_article(html)
    if structured.get("title"):
        title = structured["title"]
    if structured.get("description"):
        description = structured["description"]
    structured_dates = iso_date_candidates(structured.get("published_date", ""))
    for date in structured_dates:
        if date not in published_date_candidates:
            published_date_candidates.append(date)
    published_date = published_date_candidates[0] if published_date_candidates else ""

    body_match = re.search(r"(?is)<body\b[^>]*>(.*?)</body>", html)
    body = body_match.group(1) if body_match else html
    blocks = re.findall(r"(?is)<(?:article|main)\b[^>]*>(.*?)</(?:article|main)>", body)
    search_blocks = blocks if blocks else [body]

    raw_paragraphs: list[str] = []
    seen: set[str] = set()
    if structured.get("text"):
        for para in re.split(r"(?:\\r|\\n|\r|\n){1,}|(?<=[.!?])\s{2,}", structured["text"]):
            text = compact_text(unescape(para), max_chars=4000)
            if len(text.split()) < 5:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            raw_paragraphs.append(text)

    method = "structured_article_body" if raw_paragraphs else "paragraphs"
    if not raw_paragraphs:
        for block in search_blocks:
            for para in re.findall(r"(?is)<p\b[^>]*>(.*?)</p>", block):
                text = strip_html(para)
                if len(text.split()) < 5:
                    continue
                key = text.lower()
                if key in seen:
                    continue
                seen.add(key)
                raw_paragraphs.append(text)

    paragraphs, cleaning_flags = clean_article_paragraphs(raw_paragraphs)
    if not paragraphs:
        fallback = strip_html(" ".join(search_blocks))
        fallback_chunks = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", fallback)
        paragraphs, fallback_flags = clean_article_paragraphs(fallback_chunks)
        cleaning_flags.extend(fallback_flags)
        if not paragraphs and fallback and not is_boilerplate_paragraph(fallback):
            paragraphs = [fallback]
        method = "body_text"

    text = compact_text(" ".join(paragraphs), max_chars=max_chars)
    text = strip_boilerplate_tail(text, max_chars=max_chars)
    text = strip_future_dated_sidebar_tail(text, published_date)
    text = compact_text(text, max_chars=max_chars)
    if description and not description_redundant(description, text):
        text = compact_text(f"{description} {text}", max_chars=max_chars)
        method = f"meta_plus_{method}"
    quality_flags = article_quality_flags(text)
    quality_flags.extend(flag for flag in html_quality_flags(html, url=url) if flag not in quality_flags)
    quality_flags.extend(flag for flag in cleaning_flags if flag not in quality_flags)
    if title.lower().strip() in {"just a moment...", "just a moment"}:
        quality_flags.append("anti_bot_challenge")

    return {
        "url": url,
        "title": title,
        "description": description,
        "published_date": published_date,
        "published_date_candidates": published_date_candidates,
        "text": text,
        "text_chars": len(text),
        "extraction_method": method,
        "quality_flags": quality_flags,
        "usable": bool(text) and not any(flag in FATAL_ARTICLE_QUALITY_FLAGS for flag in quality_flags),
    }


def default_search_query(ticker: str, title: str, source: str = "", publish_date: str = "") -> str:
    quoted_title = f'"{title}"' if title else ""
    parts = [ticker, quoted_title, source, publish_date]
    return compact_text(" ".join(part for part in parts if part), max_chars=500)


def validate_search_article(
    record: dict[str, Any],
    news: dict[str, Any],
    result: dict[str, Any],
    extracted: dict[str, Any],
) -> tuple[bool, list[str], float]:
    source_title = str(news.get("title", ""))
    result_title = str(result.get("title", ""))
    extracted_title = str(extracted.get("title", ""))
    similarity = max(title_similarity(source_title, result_title), title_similarity(source_title, extracted_title))
    flags: list[str] = []
    if similarity < 0.35:
        flags.append("title_mismatch")

    article_date = str(extracted.get("published_date") or "")
    article_ord = date_ordinal(article_date)
    news_ord = date_ordinal(str(news.get("publish_date", "")))
    prediction_ord = date_ordinal(str(record.get("prediction_date", "")))
    if article_ord is not None and news_ord is not None and article_ord > news_ord:
        flags.append("article_date_after_news")
    if article_ord is not None and prediction_ord is not None and article_ord >= prediction_ord:
        flags.append("article_date_not_pre_prediction")
    return not flags, flags, similarity
