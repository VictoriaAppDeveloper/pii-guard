# Security

PII Guard reduces disclosure risk; detection is incomplete and is not a security sandbox.
Only requests routed through its supported proxy endpoints are inspected. Separate agent
tools, MCP connections and telemetry are outside that boundary.

## Reporting a vulnerability

Use the repository's **Security → Advisories → Report a vulnerability** option when available.
If private reporting is unavailable, open an issue requesting a private contact channel
without publishing exploit details, credentials, personal data or private documents.
Reproduce problems using synthetic data and include the commit, configuration variable names
without their values, affected endpoint and expected behavior.

## Keeping data out of Git

- Keep source documents in `local-data/`, private reports in `.cache/` or `private-reports/`,
  and vaults outside the repository. Ignore rules are a convenience, not access control.
- Benchmark, synthetic audit and training reports expose only aggregate metrics by default.
  `--include-sensitive` explicitly enables detailed local output with owner-only permissions.
  Detailed reports may contain originals even when detection succeeds.
- Published examples and existing detailed research reports use fabricated data only.
  Do not replace them with real documents, credentials or customer exports.
- Install the pinned Gitleaks scanner and the pre-commit hook using the README development steps.
  The scanner checks tests and examples; only exact reviewed fixture values are exempted.
- Enable GitHub secret scanning and push protection, require the independent `secrets` CI job
  and `checks`/`dependencies` jobs before merging, and enable private vulnerability reporting in repository settings.
  Workflow files alone do not enable these repository settings.

The dependency CI job queries OSV with public package names and versions from `uv.lock`.
It fails if advisories match or the database cannot provide a complete response.
Dependabot checks package and GitHub Actions updates weekly.

## Models

NER inference loads only complete local native GLiNER2/DeBERTa snapshots with safetensors.
The explicit download script pins supported snapshots; inference never downloads model code.
Custom architectures, dynamic code mappings and pickle weights are rejected. Only use
local fine-tuned snapshots from a trusted source; weights can still change detection behavior.

## If a credential was published

Revoke or rotate it first. Removing a file or making a repository private cannot retract
copies already made. Assess Git history, pull requests, logs and artifacts separately;
coordinate any history rewrite rather than force-pushing it as a routine cleanup.
