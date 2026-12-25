# Contributing

Thanks for your interest in improving this project. Contributions of all sizes
are welcome.

## Getting set up

You need an Apple Silicon Mac (MLX is Apple-only) and [uv](https://docs.astral.sh/uv/).

```bash
git clone <your-fork-url>
cd mlx-finance-lora
uv sync            # installs runtime and dev dependencies
```

## Before you open a pull request

Run the full check suite locally. All three must pass:

```bash
uv run ruff format --check .   # formatting
uv run ruff check .            # linting
uv run pytest                  # tests + 100% coverage gate
```

To auto-fix formatting and lint issues:

```bash
uv run ruff format .
uv run ruff check . --fix
```

Installing the pre-commit hooks runs these automatically on each commit:

```bash
uv run pre-commit install
```

## Guidelines

- **Coverage stays at 100%.** The test suite fails under 100% line coverage. If
  you add code, add tests. Genuinely untestable lines use `# pragma: no cover`
  with a comment explaining why.
- **Keep behaviour config-driven.** New knobs belong in the relevant file under
  `configs/`, not hard-coded. Add the key to `slm_common.validate_config` so a
  missing value fails early.
- **Match the surrounding style.** Docstrings on modules and public functions,
  `pathlib` for paths, UK English in prose and comments.
- **One focused change per pull request** with a clear description of what and
  why.

## Reporting bugs and requesting features

Use the GitHub issue templates. For security issues, see `SECURITY.md` instead
of opening a public issue.
