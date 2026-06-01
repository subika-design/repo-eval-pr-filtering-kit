#!/usr/bin/env python3
"""
Search GitHub for beginner-friendly repositories by primary language.

Uses GitHub search qualifiers (good-first-issues, help-wanted, size caps) and
re-ranks candidates with an easy_score heuristic instead of raw star count.

Outputs owner/repo (default) or full https://github.com/... URLs.

Requires: requests (see requirements.txt). Optional: GITHUB_TOKEN or GH_TOKEN in env
for higher rate limits (5000/hr vs 60/hr unauthenticated).

Examples:
  python github_repos_by_language.py python
  python github_repos_by_language.py rust --limit 20 --min-stars 500
  python github_repos_by_language.py go --format url --output repos.txt
  python github_repos_by_language.py javascript --json -o output/javascript_repos.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Iterator

import requests
from dotenv import load_dotenv

SUPPORTED_LANGUAGES = ("c", "go", "java", "javascript", "php", "python", "ruby", "rust")

# GitHub language: search uses these tokens (C is "c" on GitHub).
LANGUAGE_ALIASES = {
    "c": "c",
    "go": "go",
    "golang": "go",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",  # not in default set; allow explicit use
    "php": "php",
    "python": "python",
    "py": "python",
    "ruby": "ruby",
    "rb": "ruby",
    "rust": "rust",
    "rs": "rust",
}

SEARCH_URL = "https://api.github.com/search/repositories"
ISSUES_SEARCH_URL = "https://api.github.com/search/issues"
DEFAULT_MAX_REPO_SIZE_KB = 50_000
DEFAULT_MAX_STARS = 50_000
SEARCH_POOL_MULTIPLIER = 5
# GitHub's good-first-issues search qualifier uses the standard label name.
GOOD_FIRST_LABEL = "good first issue"
HELP_WANTED_LABEL = "help wanted"


def normalize_language(lang: str) -> str:
    key = lang.strip().lower()
    if key not in LANGUAGE_ALIASES:
        supported = ", ".join(SUPPORTED_LANGUAGES)
        raise ValueError(f"Unsupported language {lang!r}. Use one of: {supported}")
    return LANGUAGE_ALIASES[key]


def github_headers() -> dict[str, str]:
    load_dotenv()
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def build_query(
    language: str,
    min_stars: int,
    topic: str | None,
    *,
    min_good_first_issues: int = 3,
    min_help_wanted_issues: int = 2,
    max_repo_size_kb: int = DEFAULT_MAX_REPO_SIZE_KB,
    max_stars: int | None = DEFAULT_MAX_STARS,
) -> str:
    parts = [
        f"language:{language}",
        f"stars:>={min_stars}",
        f"good-first-issues:>{min_good_first_issues}",
        f"help-wanted-issues:>{min_help_wanted_issues}",
        f"size:<{max_repo_size_kb}",
        "fork:false",
        "archived:false",
    ]
    if max_stars is not None:
        parts.append(f"stars:<={max_stars}")
    if topic:
        parts.append(f"topic:{topic}")
    return " ".join(parts)


def _parse_github_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def recent_activity_score(item: dict) -> float:
    """0–2 scale: recently pushed/updated repos score higher."""
    pushed = _parse_github_datetime(item.get("pushed_at") or item.get("updated_at"))
    if pushed is None:
        return 0.0
    days = (datetime.now(timezone.utc) - pushed).days
    if days <= 7:
        return 2.0
    if days <= 30:
        return 1.5
    if days <= 90:
        return 1.0
    if days <= 180:
        return 0.5
    return 0.0


def _github_get_json(url: str, headers: dict[str, str], params: dict | None = None) -> dict:
    resp = requests.get(url, headers=headers, params=params or {}, timeout=60)
    if resp.status_code == 403 and "rate limit" in resp.text.lower():
        reset = resp.headers.get("X-RateLimit-Reset")
        if reset and reset.isdigit():
            wait = max(0, int(reset) - int(time.time()) + 1)
            print(f"Rate limited; waiting {wait}s …", file=sys.stderr)
            time.sleep(wait)
            resp = requests.get(url, headers=headers, params=params or {}, timeout=60)
    resp.raise_for_status()
    return resp.json()


def count_open_issues_by_label(
    full_name: str,
    label: str,
    headers: dict[str, str],
) -> int:
    """Count open issues with ``label`` (issues search total_count)."""
    q = f'repo:{full_name} is:issue is:open label:"{label}"'
    data = _github_get_json(ISSUES_SEARCH_URL, headers, {"q": q, "per_page": 1})
    return int(data.get("total_count") or 0)


def enrich_issue_counts(items: list[dict], headers: dict[str, str]) -> None:
    """Attach good_first_issues_count / help_wanted_issues_count on each item."""
    for item in items:
        name = item["full_name"]
        item["good_first_issues_count"] = count_open_issues_by_label(
            name, GOOD_FIRST_LABEL, headers
        )
        item["help_wanted_issues_count"] = count_open_issues_by_label(
            name, HELP_WANTED_LABEL, headers
        )


def compute_easy_score(item: dict, *, has_contributing: bool = False) -> float:
    """
    Heuristic beginner-friendliness score (higher = easier to contribute).

    easy_score ≈ good_first_issues * 5 + has_contributing * 3 + recent_activity * 2
                 - huge_repo_penalty - massive_popularity_penalty
    """
    gfi = item.get("good_first_issues_count") or 0
    hw = item.get("help_wanted_issues_count") or 0
    stars = item.get("stargazers_count") or 0
    size_kb = item.get("size") or 0

    # Cap so repos that label every issue "good first issue" do not dominate.
    gfi_for_score = min(gfi, 40)
    hw_for_score = min(hw, 40)
    score = gfi_for_score * 5.0 + hw_for_score * 1.5
    if has_contributing:
        score += 3.0
    score += recent_activity_score(item) * 2.0

    if size_kb >= 50_000:
        score -= 25.0
    elif size_kb >= 20_000:
        score -= 15.0
    elif size_kb >= 10_000:
        score -= 5.0

    if stars >= 100_000:
        score -= 30.0
    elif stars >= 50_000:
        score -= 20.0
    elif stars >= 20_000:
        score -= 5.0

    if 1_000 <= stars <= 20_000:
        score += 5.0

    open_issues = item.get("open_issues_count") or 0
    if open_issues > 0 and gfi > 0:
        gfi_ratio = gfi / open_issues
        if gfi_ratio >= 0.1:
            score += 3.0
        elif gfi_ratio >= 0.05:
            score += 1.5

    return score


def has_contributing_guide(full_name: str, headers: dict[str, str]) -> bool:
    """True if repo has CONTRIBUTING.md or CONTRIBUTING at repo root."""
    for path in ("CONTRIBUTING.md", "CONTRIBUTING"):
        url = f"https://api.github.com/repos/{full_name}/contents/{path}"
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            continue
    return False


def filter_candidates(items: list[dict], *, min_stars: int) -> list[dict]:
    """Drop repos that fail basic eligibility after search (stale index, etc.)."""
    filtered: list[dict] = []
    for item in items:
        stars = item.get("stargazers_count") or 0
        if stars < min_stars:
            continue
        if item.get("archived") or item.get("fork"):
            continue
        filtered.append(item)
    return filtered


def rank_repositories(
    items: list[dict],
    headers: dict[str, str],
    *,
    check_contributing: bool,
    contributing_check_limit: int,
) -> list[tuple[dict, float]]:
    """Score and sort repositories by easy_score (descending)."""
    contributing: dict[str, bool] = {}
    if check_contributing and items:
        to_check = items[:contributing_check_limit]
        for item in to_check:
            name = item["full_name"]
            contributing[name] = has_contributing_guide(name, headers)

    scored = [
        (item, compute_easy_score(item, has_contributing=contributing.get(item["full_name"], False)))
        for item in items
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def fetch_search_candidates(
    language: str,
    *,
    pool_size: int,
    min_stars: int,
    topic: str | None,
    sort: str,
    order: str,
    min_good_first_issues: int,
    min_help_wanted_issues: int,
    max_repo_size_kb: int,
    max_stars: int | None,
) -> list[dict]:
    """Fetch up to ``pool_size`` repo objects from GitHub search."""
    if pool_size < 1:
        return []
    if pool_size > 1000:
        raise ValueError("GitHub search returns at most 1000 repositories per query")

    headers = github_headers()
    query = build_query(
        language,
        min_stars,
        topic,
        min_good_first_issues=min_good_first_issues,
        min_help_wanted_issues=min_help_wanted_issues,
        max_repo_size_kb=max_repo_size_kb,
        max_stars=max_stars,
    )
    per_page = min(100, pool_size)
    collected: list[dict] = []
    page = 1

    while len(collected) < pool_size:
        params = {
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": per_page,
            "page": page,
        }
        data = _github_get_json(SEARCH_URL, headers, params)
        items = data.get("items") or []
        if not items:
            break

        for item in items:
            collected.append(item)
            if len(collected) >= pool_size:
                return collected

        if len(items) < per_page:
            break
        page += 1
        if page > 10:
            break

    return collected


def search_repositories(
    language: str,
    *,
    limit: int = 30,
    min_stars: int = 1000,
    topic: str | None = None,
    sort: str = "help-wanted-issues",
    order: str = "desc",
    min_good_first_issues: int = 3,
    min_help_wanted_issues: int = 2,
    max_repo_size_kb: int = DEFAULT_MAX_REPO_SIZE_KB,
    max_stars: int | None = DEFAULT_MAX_STARS,
    check_contributing: bool = True,
) -> Iterator[dict]:
    """
    Yield repo objects ranked by beginner-friendliness (up to ``limit``).

    Fetches a larger candidate pool from GitHub, scores each repo, then returns
    the top matches — not merely the most starred repos.
    """
    if limit < 1:
        return

    pool_size = min(max(limit * SEARCH_POOL_MULTIPLIER, 50), 100)
    headers = github_headers()
    candidates = fetch_search_candidates(
        language,
        pool_size=pool_size,
        min_stars=min_stars,
        topic=topic,
        sort=sort,
        order=order,
        min_good_first_issues=min_good_first_issues,
        min_help_wanted_issues=min_help_wanted_issues,
        max_repo_size_kb=max_repo_size_kb,
        max_stars=max_stars,
    )

    candidates = filter_candidates(candidates, min_stars=min_stars)
    if not candidates:
        return

    print(
        f"Scoring {len(candidates)} candidates (issue labels + easy_score) …",
        file=sys.stderr,
    )
    enrich_issue_counts(candidates, headers)

    candidates = [
        c
        for c in candidates
        if (c.get("good_first_issues_count") or 0) > min_good_first_issues
    ]
    if not candidates:
        return

    has_token = bool(os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"))
    do_contributing = check_contributing and has_token
    contributing_limit = min(len(candidates), max(limit * 2, 20))

    ranked = rank_repositories(
        candidates,
        headers,
        check_contributing=do_contributing,
        contributing_check_limit=contributing_limit,
    )

    for item, easy_score in ranked[:limit]:
        item["_easy_score"] = easy_score
        yield item


def format_repo(item: dict, fmt: str) -> str:
    full_name = item["full_name"]
    if fmt == "owner_repo":
        return full_name
    if fmt == "url":
        return item.get("html_url") or f"https://github.com/{full_name}"
    raise ValueError(f"Unknown format: {fmt}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Find beginner-friendly GitHub repositories by programming language "
            "(good-first-issues search + easy_score ranking)."
        )
    )
    ap.add_argument(
        "language",
        help=f"Primary language ({', '.join(SUPPORTED_LANGUAGES)})",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Max repositories to return (default: 30, max: 1000)",
    )
    ap.add_argument(
        "--min-stars",
        type=int,
        default=1000,
        help="Minimum star count (default: 1000)",
    )
    ap.add_argument(
        "--max-stars",
        type=int,
        default=DEFAULT_MAX_STARS,
        help=f"Maximum star count to exclude mega repos (default: {DEFAULT_MAX_STARS})",
    )
    ap.add_argument(
        "--min-good-first-issues",
        type=int,
        default=3,
        help="Search filter: good-first-issues:>N (default: 3)",
    )
    ap.add_argument(
        "--min-help-wanted",
        type=int,
        default=2,
        help="Search filter: help-wanted-issues:>N (default: 2)",
    )
    ap.add_argument(
        "--max-repo-size-kb",
        type=int,
        default=DEFAULT_MAX_REPO_SIZE_KB,
        help=f"Search filter: size:<N KB (default: {DEFAULT_MAX_REPO_SIZE_KB})",
    )
    ap.add_argument(
        "--sort",
        choices=("help-wanted-issues", "updated", "stars", "forks"),
        default="help-wanted-issues",
        help="GitHub search sort before re-ranking (default: help-wanted-issues)",
    )
    ap.add_argument(
        "--topic",
        default=None,
        help="Optional GitHub topic filter, e.g. machine-learning",
    )
    ap.add_argument(
        "--no-contributing-check",
        action="store_true",
        help="Skip per-repo CONTRIBUTING.md API checks (faster, slightly lower accuracy)",
    )
    ap.add_argument(
        "--format",
        choices=("owner_repo", "url"),
        default="owner_repo",
        help="Output as owner/repo or full GitHub URL (default: owner_repo)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Write lines to this file instead of stdout",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print JSON per line (full_name, stars, good_first_issues, "
            "easy_score, description, …)"
        ),
    )
    args = ap.parse_args(argv)
    load_dotenv()

    try:
        gh_lang = normalize_language(args.language)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1

    max_stars = args.max_stars if args.max_stars > 0 else None

    lines: list[str] = []
    try:
        for item in search_repositories(
            gh_lang,
            limit=args.limit,
            min_stars=args.min_stars,
            topic=args.topic,
            sort=args.sort,
            min_good_first_issues=args.min_good_first_issues,
            min_help_wanted_issues=args.min_help_wanted,
            max_repo_size_kb=args.max_repo_size_kb,
            max_stars=max_stars,
            check_contributing=not args.no_contributing_check,
        ):
            if args.json:
                lines.append(
                    json.dumps(
                        {
                            "full_name": item["full_name"],
                            "html_url": item.get("html_url"),
                            "stars": item.get("stargazers_count"),
                            "good_first_issues": item.get("good_first_issues_count"),
                            "help_wanted_issues": item.get("help_wanted_issues_count"),
                            "open_issues": item.get("open_issues_count"),
                            "size_kb": item.get("size"),
                            "easy_score": item.get("_easy_score"),
                            "description": item.get("description"),
                            "language": item.get("language"),
                            "updated_at": item.get("updated_at"),
                            "pushed_at": item.get("pushed_at"),
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                lines.append(format_repo(item, args.format))
    except requests.HTTPError as e:
        print(f"GitHub API error: {e}", file=sys.stderr)
        if e.response is not None:
            print(e.response.text[:500], file=sys.stderr)
        return 1
    except requests.RequestException as e:
        print(f"Request failed: {e}", file=sys.stderr)
        return 1

    if not lines:
        print(
            f"No repositories found for language={gh_lang} "
            f"(min_stars={args.min_stars}, good-first-issues:>{args.min_good_first_issues}).",
            file=sys.stderr,
        )
        return 1

    text = "\n".join(lines) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Wrote {len(lines)} repos to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
