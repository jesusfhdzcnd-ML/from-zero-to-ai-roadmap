# Contributing

Thank you for helping make **From Zero to AI Roadmap** clearer, more accurate, and more useful for beginners worldwide.

## Ways to Contribute

1. **Fix typos, broken links, or unclear explanations** in `README.md`, `RESOURCES.md`, or any module inside `docs/`.
2. **Add exercises or worked solutions** that reinforce intuition without turning concepts into opaque recipes.
3. **Improve or add runnable labs** inside `src/`. New labs must:
   - Run cleanly offline with fixed random seeds.
   - Include internal `assert` checks verifying the mathematical or statistical claim being taught.
   - Use `matplotlib.use("Agg")` and save publication-quality PNGs into `outputs/`.
   - Pass `MPLBACKEND=Agg python scripts/run_all.py`.
4. **Suggest high-signal free resources** for `RESOURCES.md` (with a one-sentence explanation of why it beats alternatives).
5. **Translations** (e.g., Spanish, Portuguese, French) in a dedicated subdirectory such as `translations/es/` once the English source is stable.

## Pull Request Workflow

1. Fork the repository and create a descriptive branch (`git checkout -b fix/typo-module-03`).
2. Make focused, minimal edits with clear commit messages.
3. If you touch Python code or links, verify locally:
   ```bash
   MPLBACKEND=Agg python scripts/run_all.py
   ```
4. Open a Pull Request describing **what** changed and **why**.

## Style Guidelines

- Write for curious beginners who respect rigor: explain the **why** and **intuition** before formulas, and never hand-wave core math.
- Prefer plain, direct prose over hype or buzzwords.
- Use GitHub-compatible LaTeX (`$...$` and `$$...$$`) and keep tables readable in raw Markdown.
- Keep code modular, typed where helpful, and free of deprecated APIs.
