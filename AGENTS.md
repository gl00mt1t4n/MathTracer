# MathTracer

Turns any image into Desmos equations. Everything image-side from MathTrace (private `gl00mt1t4n/halo-mathtrace`, commit `15c9c920`) lives here: the uncapped tracer, the budgeted searches, and the score and reward functions.

- `mathtracer/trace.py`: uncapped deterministic tracer (`contour.reference`). `uv run mathtracer IMAGE` writes `out/<name>/equations.txt`, `graph.html` (live Desmos) and `preview.png`.
- `mathtracer/search.py`: at most k equations. `budget` (per-path fit frontier, `contour.draw`) and `greedy` (fit and hatching candidates, lazy greedy on `score`, `search.draw`). CLI: `--budget K [--method budget|greedy]`.
- `mathtracer/score.py`: `target`, `score` (tone plus line F-scores, the old GRPO reward; it overrates hatching), `fidelity` (contour-only, the honest one).
- `examples/gallery.py` rebuilds `examples/gallery.png`; image licenses in `examples/SOURCES.md`.
- Local only, gitignored: `data/` (open films, frames, MathTrace's text-to-Desmos logs), `research/` (prototype sheets, some with copyrighted frames).
- Check: `uv run pytest && uv run ruff check .`

Rules:
- Never delete or cap `trace()`. Experiments live beside it.
- The ports were byte-identical to MathTrace on 8 images at k = 64 and 256; a change that alters output must say so in its commit.
