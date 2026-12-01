# Security Policy

## Supported Scope

Security updates and fixes apply to the `main` branch of `purananuru-rag`, including:

- Root web server (`app.py`) and FastAPI backend (`backend/app/`)
- Database migrations and query/retrieval services (`backend/app/rag/`, `backend/app/services/`)
- Browser client assets (`ui/`)

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, exposed credentials, or injection bugs.

Instead:
1. Use GitHub **Private Vulnerability Reporting** (**Security -> Advisories -> Report a vulnerability**), or contact the repository maintainer directly via GitHub.
2. Include steps to reproduce, affected endpoints or files, and potential impact.
3. Allow reasonable time for triage and remediation before public disclosure.

## Security & Deployment Guidelines

- **Never commit secrets**: Store API keys and DB credentials exclusively in `.env` / `backend/.env` (both are gitignored).
- **Change default database credentials**: Update `POSTGRES_USER` and `POSTGRES_PASSWORD` in `infrastructure/docker/docker-compose.yml` (via environment variables) and `DATABASE_URL` before deploying beyond local `127.0.0.1`.
- **Restrict CORS (`ALLOWED_ORIGINS`)**: Set explicit frontend origins via `ALLOWED_ORIGINS` in both `app.py` and `backend/app/main.py` before exposing the service over a network.
- **Add Rate Limiting & TLS for Public Hosting**: If deploying publicly, place the app behind a TLS reverse proxy (e.g., Nginx/Caddy/Cloudflare) with request rate limiting on `/api/chat`, `/api/query`, and `/api/dictionary`.
- **LLM & Prompt Grounding**: Retrieved classical verse texts are framed as reference context only (`SYSTEM_PROMPT`); browser rendering HTML-escapes all output via `esc()` before DOM insertion.
