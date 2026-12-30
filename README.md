# Axit Research AI V1

A personal, fact-checked AI business research agent built with **Python**, **Streamlit**, **Claude API with Web Search**, **SQLite**, **BeautifulSoup**, **Pandas**, and **OpenPyXL**.

It discovers real companies by **industry** and **location**, ethically researches their public websites, verifies every extracted field, saves everything to SQLite with full history and duplicate detection, and exports clean **Excel (.xlsx)** and **CSV** reports.

---

## Core Features

- **Simple Inputs:** Business category, location, and number of companies (defaults to `5` for initial V1 validation).
- **Autonomous Discovery:** Uses Claude's built-in `web_search` tool to find real operating businesses.
- **Ethical Public Website Research:** Uses BeautifulSoup + `robots.txt` checking + per-domain rate limiting + HTTP 401/403/429 compliance.
- **Structured Extraction:**
  - Company name
  - Business email
  - Business phone
  - Website
  - Address
  - Company LinkedIn URL (`linkedin.com/company/...` only)
  - Business services
  - Source evidence URLs & research date
- **Field-Level Verification Status:** Every field is labeled `Verified (Website)`, `Verified (Web Search)`, `Partially Verified`, or `Not Found`.
- **Duplicate Detection:** Normalizes company names (ignoring suffixes like *Pvt. Ltd.*, *Inc.*, *LLC*) and website domains to skip duplicates automatically.
- **Live Progress & Execution Logs:** Watch every step live inside Streamlit.
- **Stop, Pause & Resume:** Persistent SQLite checkpointing lets you pause or resume jobs cleanly without re-running discovery.
- **Research History & Exports:** Inspect past jobs anytime and export styled Excel (`.xlsx`) or CSV reports.

---

## Strict Compliance & Cost Guardrails

- **Never fabricates data:** Missing fields are always normalized to `Not Found`.
- **Public business contact data only:** Ignores personal employee LinkedIn profiles and never sends outreach messages.
- **Respects site access rules:** Checks `robots.txt`, applies rate-limit delays, and never bypasses HTTP 403/429/login walls.
- **Protected API keys:** Reads `ANTHROPIC_API_KEY` only from environment variables, local `.env` (git-ignored), or Streamlit secrets — never hardcoded.
- **Request & USD Cost Controls:** Enforces per-job caps on Claude API calls, web searches, and estimated USD spend.

---

## Project Structure (Built Phase by Phase)

| Phase | File | What it does (Beginner-Friendly) |
|---|---|---|
| **Phase 1** | `axit_research/config.py` | Loads environment variables safely and defines rate-limit and cost caps. |
| **Phase 1** | `axit_research/models.py` | Defines clean data shapes (`ResearchJob`, `CompanyCandidate`, `CompanyRecord`) and duplicate normalization helpers. |
| **Phase 1** | `axit_research/database.py` | Manages the local SQLite database (`research_jobs`, `job_candidates`, `companies`, `research_logs`). |
| **Phase 2** | `axit_research/scraper.py` | Respects `robots.txt` and rate limits, fetches homepage + Contact/About pages, and parses contacts with BeautifulSoup. |
| **Phase 3** | `axit_research/claude_researcher.py` | Calls Claude API with `web_search_20250305`, tracks token/search costs, and runs anti-fabrication verification guardrails. |
| **Phase 3b** | `axit_research/gemini_researcher.py` | Free-tier friendly alternative using Gemini API (`AIza...` AI Studio or `AQ...` Vertex Express) + free DuckDuckGo search with identical verification guardrails. |
| **Phase 4** | `axit_research/orchestrator.py` | Runs research jobs in the background with live logging, duplicate skipping, and Stop / Pause / Resume checkpoints. |
| **Phase 4** | `axit_research/exporter.py` | Exports results to UTF-8 CSV (Pandas) and color-coded multi-sheet Excel `.xlsx` (OpenPyXL). |
| **Phase 5** | `app.py` | Interactive Streamlit web dashboard with sidebar toggle between Gemini Free Mode and Claude API. |
| **Phase 5** | `validate_five_companies.py` | One-command CLI script to validate live research on 5 real companies. |

---

## Quick Start (Clone from GitHub & Run)

### 1. Clone the repository
```bash
git clone https://github.com/axit-commits/all-bot.git
cd all-bot
```

### 2. Create a virtual environment & install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure an API Key safely (Choose ONE)
Copy `.env.example` to `.env` and add your key (never commit `.env` to GitHub):
```bash
cp .env.example .env
```
- **Free Tier Friendly (No Card Needed):** Create a free key at https://aistudio.google.com/app/api-keys (without linking billing) and set:
  ```bash
  export GEMINI_API_KEY="your-key-here"
  ```
- **Or Claude API (Prepaid Credits):** Set:
  ```bash
  export ANTHROPIC_API_KEY="sk-ant-..."
  ```

### 4. Run Automated Tests
```bash
pytest -v
```

### 5. First Live Validation (5 Companies)
Run the 5-company validation test first before scaling up:
```bash
python validate_five_companies.py --category "Solar Energy Companies" --location "Pune, India" --count 5
```
This prints live logs, saves results into `data/axit_research.db`, and creates both Excel and CSV files inside `exports/`.

### 6. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## GitHub Actions CI

Every push and pull request to `main` automatically runs `.github/workflows/ci.yml` to verify all unit tests and the Streamlit app smoke test.
