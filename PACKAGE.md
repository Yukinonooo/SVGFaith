# SVGFaith-Score

How closely does a rendered SVG follow its prompt? Get a score from 0 to 1 and inspect each visual requirement. No reference image or benchmark download is required. This metric measures prompt faithfulness, not beauty, valid SVG syntax or editability.

[Try eight precomputed examples](https://xvision-lab.com/#svgfaith) · [GitHub](https://github.com/Yukinonooo/SVGFaith) · [Paper](https://arxiv.org/abs/2611.06048) · [Dataset](https://huggingface.co/datasets/Yukinonooo/SVGFaith)

## Install and score

Use Python 3.10+ and a PyTorch build suitable for your machine. Install the package from PyPI with `python -m pip install svgfaith` or run `python -m pip install .` at the repository root. The first inference downloads two 9B checkpoints unless already cached. No weights are bundled in the package. The CLI loads one model at a time, in bfloat16, using CUDA when available or CPU otherwise.

```bash
svgfaith --prompt "A red apple on a white table, with no text." --image output.png
```

Use a PNG or JPEG rendering of the SVG. The scorer composites transparency over white and resizes to 448 × 448. A single result contains `score` and `questions`. Each question has an ID, text, polarity, parents and a probability of meeting the requirement before dependency discounts.

## Python

```python
from svgfaith import SVGFaith

metric = SVGFaith()
prompt = "A navy whale above a gold starfish."
scores = metric.score(prompts=[prompt, prompt], images=["a.png", "b.png"])
print(scores)  # list of floats in input order
details = metric.score(prompt, "a.png", return_details=True)
print(details["score"], details["questions"])
metric.close()
```

A single prompt and path return a float. Two equal-length sequences return a list. With `return_details=True`, each score becomes a dictionary. Use file paths, not raw SVG code. A batch runs in two stages. All distinct prompts are decomposed first, then images are verified in order. This amortizes loading, without changing the per-question generation protocol.

Repeated prompts share their question graph within a batch. Each instance also retains up to 256 graphs in memory across calls. Set `cache_size=0` to disable cross-call caching or call `clear_cache()`. Images and scores are not cached. Use `SVGFaith(keep_resident=True)` only if both checkpoints fit together. Otherwise a new prompt after the visual stage can trigger a model reload. Use `close()` to release model references and clear the cache. Do not share a single instance between concurrent calls.

## JSONL

For a file named `inputs.jsonl`:

```json
{"id": "a", "prompt": "A navy whale above a gold starfish.", "image": "a.png"}
{"id": "b", "prompt": "A navy whale above a gold starfish.", "image": "b.png"}
```

```bash
svgfaith --input inputs.jsonl --output scored.jsonl
```

Image paths resolve relative to the input JSONL. The output preserves input fields and order, adding `score` and `questions`. Existing output files and conflicting field names are rejected. The run stops on an error without dropping rows or assigning fallback scores. Output is written after the batch completes. Split very large manifests into independent files to limit memory use.

## Reproducibility

The [decomposer](https://huggingface.co/Yukinonooo/SVGFaith-Decomposer) reads text only, with thinking enabled. [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) checks individual requirements with thinking disabled. The released scorer uses unique-ancestor gating at α = 0.5. To use local checkpoints, set `--decomposer` and `--vqa`, or pass their paths to `SVGFaith(decomposer=..., vqa=...)`. Only use trusted model sources. Record your checkpoint revisions, renderer and scoring environment for comparisons.

See the [repository](https://github.com/Yukinonooo/SVGFaith) for evaluation on released scores, data licensing and [citation](https://github.com/Yukinonooo/SVGFaith/blob/main/CITATION.bib).
