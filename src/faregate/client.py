"""Single outbound HTTP client for all Faregate network access.

Every fetch in the codebase goes through FetchClient, which enforces:
robots.txt compliance, a per-domain request budget, a per-domain minimum
interval between requests, timeouts, and retry with exponential backoff.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from urllib.parse import urlparse

USER_AGENT = "faregate/0.1 (research tool; respects robots.txt)"


class BudgetExceededError(RuntimeError):
    """Raised when the per-domain request budget is exhausted."""


class RobotsDisallowedError(RuntimeError):
    """Raised when robots.txt disallows fetching a URL."""


@dataclass
class FetchClient:
    """Rate-limited, robots-aware HTTP client.

    Args:
        per_domain_budget: max requests per domain per client lifetime.
        min_interval_s: minimum seconds between requests to the same domain.
        timeout_s: socket timeout per request.
        retries: attempts per URL; backoff doubles each retry.
    """

    per_domain_budget: int = 25
    min_interval_s: float = 1.0
    timeout_s: float = 30.0
    retries: int = 3
    _robots: dict[str, urllib.robotparser.RobotFileParser] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)
    _last_at: dict[str, float] = field(default_factory=dict)

    def fetch(self, url: str) -> bytes:
        """Fetch a URL, enforcing robots.txt, budget, rate limit, and retries."""
        domain = urlparse(url).netloc
        if not self._allowed(domain, url):
            raise RobotsDisallowedError(url)
        if self._counts.get(domain, 0) >= self.per_domain_budget:
            raise BudgetExceededError(f"{domain}: budget {self.per_domain_budget} exhausted")

        self._throttle(domain)
        self._counts[domain] = self._counts.get(domain, 0) + 1

        delay = 1.0
        last_err: Exception | None = None
        for _ in range(self.retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return resp.read()  # type: ignore[no-any-return]
            except (urllib.error.URLError, TimeoutError) as err:
                last_err = err
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"fetch failed after {self.retries} attempts: {url}") from last_err

    def _allowed(self, domain: str, url: str) -> bool:
        if domain not in self._robots:
            # Fetch robots.txt with our own User-Agent: RobotFileParser.read()
            # uses the default urllib UA, which some CDNs 403, and a 403 makes
            # the parser disallow everything.
            parser = urllib.robotparser.RobotFileParser()
            try:
                req = urllib.request.Request(
                    f"https://{domain}/robots.txt", headers={"User-Agent": USER_AGENT}
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    parser.parse(resp.read().decode("utf-8", errors="replace").splitlines())
            except urllib.error.HTTPError as err:
                if err.code in (401, 403):
                    parser.disallow_all = True  # type: ignore[attr-defined]
                else:  # 404 etc.: no robots policy, allow-all per the standard
                    parser.allow_all = True  # type: ignore[attr-defined]
            except OSError:
                parser.allow_all = True  # type: ignore[attr-defined]
            self._robots[domain] = parser
        return self._robots[domain].can_fetch(USER_AGENT, url)

    def _throttle(self, domain: str) -> None:
        elapsed = time.monotonic() - self._last_at.get(domain, 0.0)
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_at[domain] = time.monotonic()
