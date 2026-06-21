# Experiments Workspace

Use this directory for new ideas instead of adding one-off files to the repository root.

## Suggested structure

Create one folder per experiment, for example:

```text
experiments/
  2026-04-weather-refinement-v2/
    README.md
    configs/
    notes/
    scripts/
```

## Conventions

- Put experiment notes and assumptions in a local `README.md`
- Keep reusable code in the main project modules when it becomes stable
- Save large outputs in `artifacts/` rather than inside the experiment folder
- Prefer dataset- and model-specific config files over editing shared entrypoints directly
