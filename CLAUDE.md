# pii-guard

## Project profile

- Language: Russian (communication); code, comments and commits in English.
- Jurisdiction: EU (user).
- Mode: pet (since 2026-11-10, personal tool).
- Stack: Python 3.11, uv, Starlette + httpx, optional GLiNER2 (PyTorch CPU), Ollama.

## Notes

- Tests never use real personal data; fake values only.
- The Claude Code sandbox denies `*.pem`, so `uv sync` that installs `certifi` and
  anything that opens an HTTPS client fail inside it. Run installs as `! uv sync`;
  for local smoke tests set `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`.

## Next session

- On 2026-11-14 the user requested resuming on 2026-11-15 with a compact, fully
  local PII detector. See [the saved checkpoint](docs/next-session.md).
