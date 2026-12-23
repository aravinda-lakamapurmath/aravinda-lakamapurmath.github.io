# AI Engineering Lab

Source for [aravinda-lakamapurmath.github.io](https://aravinda-lakamapurmath.github.io) — experiments, a technology radar, and notes on data platforms and the pipelines that feed AI systems.

Single static page. No build step, no dependencies, no external requests.

## Deploy

GitHub Pages, served from the `main` branch root.

1. Create a repo named `aravinda-lakamapurmath.github.io` (public).
2. Push this directory to `main`.
3. Settings → Pages → Source: *Deploy from a branch* → `main` / `/ (root)`.

`.nojekyll` stops Jekyll from processing the directory.

## Structure

- `index.html` — the whole site: markup, styles, and the interactive watermark demo
- `.nojekyll` — bypass Jekyll

## Notes

The watermark demo is a simulation, not a recording of a production run. It shows why a
wall-clock watermark loses rows that a manifest `transactionTime` watermark keeps.
