# Contributing Guidelines

Thank you for contributing to **Multimodal Emotion Recognition Using Deep Learning**.

## Branching Strategy
- `feature/<topic>` — New ML models, dataset loaders, backend routes, or UI views
- `fix/<topic>` — Bug fixes with regression tests
- `refactor/<topic>` — Code cleanup preserving public contracts
- `test/<topic>` — Unit, integration, component, or E2E test additions
- `research/<topic>` — Ablations, statistical evaluations, plots, and benchmarks
- `docs/<topic>` — Architecture, API, training, or academic documentation
- `ci/<topic>` — CI/CD workflow and tooling improvements

## Commit Convention
Use Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `research:`, `ci:`):
- Keep commits atomic and reviewable.
- Never commit empty changes, duplicate commit messages, or fabricated metrics.

## Pull Request Checklist
1. Ensure Python linting passes: `ruff check .`
2. Ensure backend & ML tests pass: `pytest tests/ -v`
3. Ensure frontend builds & passes tests: `cd frontend && npm run build && npm test -- --run`
4. Reference the corresponding Milestone (`M1`–`M10`) and Issue in the PR description.
