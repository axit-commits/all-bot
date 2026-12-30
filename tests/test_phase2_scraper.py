"""Phase 2 tests: Ethical BeautifulSoup scraper, robots.txt enforcement, and rate limits."""

from __future__ import annotations

from dataclasses import dataclass

from axit_research.config import ResearchConfig
from axit_research.scraper import PublicWebsiteScraper


@dataclass
class FakeResponse:
    url: str
    status_code: int
    text: str
    headers: dict[str, str]


class FakeSession:
    """In-memory HTTP session so scraper tests run offline and deterministically."""

    def __init__(self, routes: dict[str, FakeResponse]) -> None:
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.requested_urls: list[str] = []

    def get(self, url: str, timeout: int = 10, allow_redirects: bool = True) -> FakeResponse:
        self.requested_urls.append(url)
        if url in self.routes:
            return self.routes[url]
        return FakeResponse(url=url, status_code=404, text="Not Found", headers={"Content-Type": "text/html"})


def test_scraper_extracts_public_contacts_and_follows_contact_page() -> None:
    home_html = """
    <html>
      <head>
        <title>GreenWave Solar Solutions</title>
        <meta name="description" content="Commercial rooftop solar EPC and maintenance in Pune.">
      </head>
      <body>
        <h1>GreenWave Solar</h1>
        <p>We design and install commercial solar power plants.</p>
        <a href="/contact">Contact Us</a>
        <a href="https://www.linkedin.com/company/greenwave-solar/">LinkedIn</a>
      </body>
    </html>
    """
    contact_html = """
    <html>
      <head><title>Contact - GreenWave Solar</title></head>
      <body>
        <a href="mailto:sales@greenwavesolar.in">sales@greenwavesolar.in</a>
        <a href="tel:+91-20-6655-4433">+91-20-6655-4433</a>
        <address>402 Solar Park, Baner Road, Pune 411045, Maharashtra, India</address>
      </body>
    </html>
    """
    routes = {
        "https://greenwavesolar.in/robots.txt": FakeResponse(
            url="https://greenwavesolar.in/robots.txt",
            status_code=200,
            text="User-agent: *\nAllow: /\n",
            headers={"Content-Type": "text/plain"},
        ),
        "https://greenwavesolar.in": FakeResponse(
            url="https://greenwavesolar.in",
            status_code=200,
            text=home_html,
            headers={"Content-Type": "text/html"},
        ),
        "https://greenwavesolar.in/contact": FakeResponse(
            url="https://greenwavesolar.in/contact",
            status_code=200,
            text=contact_html,
            headers={"Content-Type": "text/html"},
        ),
    }

    sleep_calls: list[float] = []
    cfg = ResearchConfig(request_delay_seconds=0.5, max_pages_per_company=3)
    scraper = PublicWebsiteScraper(
        config=cfg,
        session=FakeSession(routes),  # type: ignore[arg-type]
        sleep_fn=sleep_calls.append,
    )

    result = scraper.research_website("https://greenwavesolar.in")

    assert result.succeeded is True
    assert len(result.pages_visited) == 2
    assert "sales@greenwavesolar.in" in result.emails
    assert "+91-20-6655-4433" in result.phones
    assert "https://www.linkedin.com/company/greenwave-solar" in result.linkedin_urls
    assert any("Baner Road" in addr for addr in result.addresses)
    # Rate limiter should have slept between requests to the same domain
    assert len(sleep_calls) >= 1


def test_scraper_respects_robots_txt_disallow() -> None:
    routes = {
        "https://privatecorp.example/robots.txt": FakeResponse(
            url="https://privatecorp.example/robots.txt",
            status_code=200,
            text="User-agent: *\nDisallow: /\n",
            headers={"Content-Type": "text/plain"},
        ),
        "https://privatecorp.example": FakeResponse(
            url="https://privatecorp.example",
            status_code=200,
            text="<html><body>secret@privatecorp.example</body></html>",
            headers={"Content-Type": "text/html"},
        ),
    }
    session = FakeSession(routes)
    scraper = PublicWebsiteScraper(
        config=ResearchConfig(request_delay_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    result = scraper.research_website("https://privatecorp.example")
    assert result.succeeded is False
    assert result.emails == []
    assert "https://privatecorp.example" in result.blocked_urls
    # Homepage must NEVER have been fetched after robots.txt disallowed it
    assert "https://privatecorp.example" not in session.requested_urls


def test_scraper_stops_on_http_403() -> None:
    routes = {
        "https://restricted.example/robots.txt": FakeResponse(
            url="https://restricted.example/robots.txt",
            status_code=404,
            text="",
            headers={"Content-Type": "text/plain"},
        ),
        "https://restricted.example": FakeResponse(
            url="https://restricted.example",
            status_code=403,
            text="Forbidden",
            headers={"Content-Type": "text/html"},
        ),
    }
    scraper = PublicWebsiteScraper(
        config=ResearchConfig(request_delay_seconds=0.0),
        session=FakeSession(routes),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    result = scraper.research_website("https://restricted.example")
    assert result.succeeded is False
    assert any("HTTP 403" in err for err in result.errors)
