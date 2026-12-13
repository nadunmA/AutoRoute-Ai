# Contributing to AutoRoute AI ⚡

Thank you for your interest in contributing to **AutoRoute AI**! Whether you're fixing a bug, adding a new language validator, improving routing calibration, or polishing documentation, your help is welcome.

---

## 🛠️ Local Development Setup

1. **Fork & Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/AutoRoute-Ai.git
   cd AutoRoute-Ai
   ```

2. **Create a Python 3.12+ virtual environment & install dev dependencies**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. **Verify your environment**
   ```bash
   autoroute doctor
   pytest -v tests/
   ```

---

## 📋 Pull Request Guidelines

- **Branch Naming:** Use descriptive branches (`feat/your-feature`, `fix/bug-name`, `docs/topic`).
- **Commit Messages:** Follow [Conventional Commits](https://www.conventionalcommits.org/) (e.g., `feat(router): ...`, `fix(cache): ...`, `docs(readme): ...`).
- **Tests:** All existing tests must pass (`pytest -v tests/`). Add unit tests in `tests/` for any new routing, caching, or validation logic.
- **Formatting & Linting:** Keep code clean and readable (`ruff check src/ tests/`).
- **No Secrets or Runtime Logs:** Never commit `.env`, API keys, `logs/`, or `.db` files.

---

## 🌱 Good First Issues

Looking for a place to start? Here are great scoped areas for new contributors:

1. Add unit tests for `src/autoroute/validation/polyglot.py` (Go, Rust, JS/TS syntax edge cases).
2. Add keyboard filter shortcuts (`f` for route filtering, `l` for language breakdown) to `cli/dashboard.py`.
3. Add a multi-language execution sandbox adapter in `src/autoroute/validation/sandbox.py` for Node.js or Go.
4. Expand `data/realworld_eval.jsonl` with additional SQL, Rust, or TypeScript debugging prompts.
5. Add OpenAI Python SDK integration examples in a `docs/examples/` directory.
