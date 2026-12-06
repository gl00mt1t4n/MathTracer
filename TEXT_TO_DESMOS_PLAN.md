# Text to Desmos at zero spend

Type an original scene. Watch editable curves and colored fills build the drawing in Desmos. Then edit a curve or recolor a shape in the graph. The model writes the geometry from text alone. No image generator, reference image, template lookup, or image tracer runs at inference. Keep the deterministic image CLI and its default output unchanged.

Landing order: **PR1, PR2, PR3, PR4, PR5.** PR1 and PR2 can branch from trunk independently. PR3 needs both. PR4 needs PR3. PR5 needs PR4. No pull requests have been opened. Export interaction review is required on PR5 before merge or publication.

```mermaid
flowchart LR
    Trunk --> P1[PR1 Freeze evaluation]
    Trunk --> P2[PR2 Compile compact drawings]
    P1 --> P3[PR3 Build training pairs]
    P2 --> P3
    P3 --> P4[PR4 Train a small model]
    P4 --> P5[PR5 Validate quality and demo]
```

## What we already know

- The previous pilot recovered 22 curated examples, mostly single objects, and 12 drawings of six distinct scenes. Some teacher drawings were recognizable from text alone. Stock Qwen3-4B drew overlapping curves even when the equations parsed. No fine-tune has been verified. Reuse eligible examples for development, not as the final test. The old scratch baseline is not at its recorded path. Rebuild the comparison with the actual training base model.
- A fixed 256-expression cap stripped detail from many traced frames. Expression count also hides geometry cost: the Superman color export put 18,468 vertices into eight fill expressions. See [`fills.py`](mathtracer/fills.py) and the [source manifest](examples/SOURCES.md). That exact export is a visual reference, not a training target.
- Compare two representations. Plain lists of the existing bounded curves plus compact filled contours are the starting point. Repeated named groups and transforms can save tokens, but require the model to learn another syntax. Add only the construct that reduces measured token cost without sacrificing detail. Do not start with a general SVG engine or a new expression language for the tracer.

## PR1. Freeze a test people can judge

- [ ] **Depends on:** Trunk. **Files:** `training/eval.py`, `training/eval_prompts.jsonl`, `tests/test_text_eval.py`.
- [ ] **Build:** Freeze a separate development set and 48 final prompts, 12 each for objects, spatial compositions, characters, and detailed scenes. Write the visible checklist for every prompt before generating outputs. Include minimal pairs that swap a color or position. Keep character descriptions separate from name-only identity checks. Exclude evaluation identities where designated, exact source works, near duplicates, and the held-out combinations from training. Keep the old 12 prompts out of future training as well.
- [ ] **Unit check:** An invalid or empty drawing counts as a failure. A missing result cannot leave the denominator. A pair with reversed positions fails its relationship check.
- [ ] **Live check:** Use anonymized, shuffled reference traces and stock or teacher samples to calibrate the rubric. Two reviewers label the main subject before seeing the prompt, then score required objects, attributes, positions, and edge and color detail. If reviewers agree on validity but disagree on the subject or requested details for more than 2 of 12 calibration samples, fix the rubric before freezing it. Judge subject recognition against close alternatives, not against unrelated categories. Words drawn on the canvas do not count as drawings of the subject.
- [ ] **Performance check:** On 12 local PNGs, record time to prepare the same manual comparison from trunk, then the script time. Fail if the script takes more than 10 seconds of local processing, excluding human scoring.

## PR2. Prove the geometry can carry the detail

- [ ] **Depends on:** Trunk. **Files:** `training/drawing.py`, `training/labels.py`, `tests/test_text_drawing.py`. Reuse the existing [`lang.py`](mathtracer/lang.py) curve grammar and [`trace.py`](mathtracer/trace.py) path extraction where applicable. No default CLI change.
- [ ] **Build:** Use one drawing record with a fixed canvas, a small palette, ordered closed fill contours with optional holes, and bounded strokes. Compile validated geometry to native Desmos expressions. Trace compact contours and simplify shared boundaries once. Decompose holes into valid polygons in the compiler, not thousands of emitted training tokens. Reject malformed, nonfinite, or over-limit input as data. Never execute model output as code or allow it to load an image.
- [ ] **Unit check:** Touching colors, a hole over another color, an occlusion, and an out-of-bounds path. Validate geometry before rendering. Compare the same ordinary image outputs with trunk byte for byte.
- [ ] **Live check:** Export 12 varied, cleared examples, including a face, a textured object, and a detailed cel scene. Use the current uncapped color trace as the reference. In live Desmos, require all exports to render without visible seams or filled holes. On a blind side-by-side review, at least 10 of 12 compact labels must preserve the subject and the listed identifying details. If it looks like hatching or drops the eyes, change the representation or labels before training.
- [ ] **Performance check:** Measure trunk expression count, vertex count, and serialized size first on those 12 images. Then count candidate tokens with the pinned training tokenizer. Require the 90th percentile complete training row to fit 4,096 tokens without truncation. A small expression count alone is not a pass. If one compact representation fails, test a shared-point or repeated-group encoding on the same fixtures; do not meet the cap by dropping identifying details.

## PR3. Make training answers without paid teachers

- [ ] **Depends on:** PR1 and PR2. **Files:** `training/build_pairs.py`, `training/sources.jsonl`, `tests/test_text_pairs.py`. Keep generated datasets and original image downloads under ignored `data/`.
- [ ] **Build:** Collect 200 distinct, accepted caption-and-drawing pairs for the pilot, across the evaluation categories. Start with [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) and [Smithsonian Open Access](https://www.si.edu/openaccess). Prefer cleared CC0 and public-domain works. Record source URLs, authors, rights, original work IDs, and derivative provenance. Check rights on each actual asset. Add original synthetic compositions only where real art lacks explicit pose, color, counts, or spatial relations. Generate the answers locally with PR2. Captions must describe what remains visible in the rendered answer. A filename, rewritten caption, or second crop does not count as a new source work.
- [ ] **Unit check:** Splits group by whole source work and designated held-out identities. Flag near-duplicate images before splitting. Reject missing rights, parser errors, blank renderings, and overlength rows.
- [ ] **Live check:** Audit a fixed, stratified sample of 24 paired prompts and renders. Require at least 22 to retain the captioned subject and details. Keep detailed scenes in the mix. If captions become the bottleneck, caption the highest-detail images first. Use original procedural compositions to fill specific gaps, not to inflate the count.
- [ ] **Performance check:** Record 12-image throughput for direct tracing before adding dataset processing. The builder must handle the same sample in at most three times that local processing time, excluding downloads and human review. Log accepted pairs per source, wall time, and output tokens. Prioritize sources by accepted pairs, not by download count.

## PR4. Run one checkpointable supervised fine-tune

- [ ] **Depends on:** PR3. **Files:** `training/finetune.ipynb`, `training/requirements.txt`, `training/generate.py`, `tests/test_text_generation.py`. Keep GPU dependencies out of the tracer.
- [ ] **Build:** Start with [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), thinking disabled. Train a low-rank adapter on the drawing tokens, with prompt tokens excluded from the loss. Save adapters and run metadata to authorized storage so a lost session does not erase progress. Use only authorized, cleared files in a hosted runtime. Run the untuned model on the development set with the same prompt, renderer, decoding settings, and generation limit. No paid captioning, judge, or reinforcement learning. If the small model learns syntax but not detail, compare against [OmniSVG](https://github.com/OmniSVG/OmniSVG) or a larger base only if a free session fits. OmniSVG is a vector-drawing comparator, not evidence that we trained a Desmos model, and its dataset is not automatic training material.
- [ ] **Unit check:** Verify padding and prompt masking, deterministic split membership, and checkpoint resume without rereading held-out examples as training data.
- [ ] **Live check:** Train, save, reload, and generate on unseen development prompts with no reference image. In a blind comparison of 12 development prompts, the adapted model must win at least 8 on recognition and requested details. It must also correctly respond to at least four of six minimal pairs in both directions. Syntax-only improvement does not pass.
- [ ] **Performance check:** In a [free Colab runtime](https://research.google.com/colaboratory/faq.html), first measure base generation time and peak memory. Run 50 training steps and measure throughput on long rows, peak memory, and checkpoint overhead. Fail if the estimated run exceeds two hours of available free GPU time or runs out of memory at the target length. Try checkpointing or a smaller base before cutting detail. Free GPU access is not guaranteed. Without it, keep working locally on labels and evaluation. Do not buy compute.

## PR5. Prove the recognizable, detailed demo

- [ ] **Depends on:** PR4. **Files:** `training/export.py`, `training/report.md`, `tests/test_text_export.py`. Review the graph interaction with the operator before merge. No hosted app or automatic public post.
- [ ] **Build:** Render every frozen prompt exactly once per declared model and seed policy, including failures. For matched caption-and-image cases, show the unchanged image trace as a visual reference, the untuned model, and the tuned model. Report the name-only result separately from the description result. Record where the model guesses an identity wrong. Produce one editable graph reveal that shows silhouette first, then detail and flat-color shading. A launch-quality demo must let the viewer edit the resulting expressions.
- [ ] **Unit check:** Every exported object is Desmos math or style data. Invalid input is rejected. A hidden raster image cannot provide the picture.
- [ ] **Live check:** On 48 unseen prompts, require at least 40 recognizable subjects and 36 drawings that satisfy the written detail checklist. Require at least 8 per category to satisfy both. On a 12-image reference subset, require at least 9 tuned drawings to match the uncapped trace's detail band on a blind rubric. Judge the visibility of distinguishing details and shading, not pixel alignment or a specific layout. Open and edit one curve and one fill in live Desmos. Report the full sheet and representative failures. Do not claim parity if that reference check fails.
- [ ] **Performance check:** Measure stock and adapted generation under matched limits on the same machine. Separately measure graph load from trunk `--color` on the matched image subset, before timing generated graph files. Fail the demo if its 90th percentile graph load is over twice the reference or any tested graph takes more than five seconds to become editable after the Desmos library loads. Report generation and graph load separately.

## Cost and decisions

Spending limit: **$0.** No new paid account, chargeable GPU job, or credit-card requirement. Free access, data quality, and the small model's ability to compose are unproven. If a free GPU login or other user action is necessary, report the exact blocker and viable free alternatives. If clean data or compact labels fail, change that part before scaling training. If the model cannot beat the base model on descriptions, do not spend extra compute on a launch demo. The quality bar stays high even if the first result stays private.
