# desmos-tracer

Turns any image into Desmos equations with the uncapped deterministic tracer from MathTrace (halo-mathtrace `15c9c920`, `contour.reference`). No model, no reward, no line budget.

- Run: `uv run desmos-tracer IMAGE` writes `out/<name>/equations.txt`, `graph.html` (live Desmos) and `preview.png`.
- Check: `uv run pytest && uv run ruff check .`
- Never delete or cap the tracer. Experiments with budgets, search or models live beside it and leave `trace()` unchanged.
- A change to `trace.py` must keep its output byte-identical on sample images unless the change is meant to alter the drawing; say which in the commit.
