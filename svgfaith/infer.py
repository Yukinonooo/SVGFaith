"""Run SVGFaith-Score on a prompt and rendered image or a JSONL file.

The released score is three steps:

1. ``Yukinonooo/SVGFaith-Decomposer`` reads only the prompt. Thinking stays
   on, sampling is greedy, and questions are recovered with
   ``greedy_question_salvage_v1``.
2. Unmodified ``Qwen/Qwen3.5-9B`` answers each question on the image with
   thinking off and one generated token. The image is flattened onto white
   and resized to 448. The requirement probability is
   ``P(Yes) / (P(Yes) + P(No))`` under the polarity-aware prompt.
3. ``unique_ancestor_score`` aggregates those probabilities with alpha 0.5.
   Salvage stores 1-based tuple ids; they are converted to list indices here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import OrderedDict
from os import PathLike
from pathlib import Path

from PIL import Image

from svgfaith.aggregate import unique_ancestor_score
from svgfaith.salvage import salvage_questions


PROMPTS = Path(__file__).with_name("prompts")
DECOMPOSER_ID = "Yukinonooo/SVGFaith-Decomposer"
VQA_ID = "Qwen/Qwen3.5-9B"
IMAGE_SIZE = 448
DECOMPOSER_MAX_NEW_TOKENS = 40000

VQA_SYSTEM = (
    "You are a visual requirement verifier. Inspect only the single "
    "provided image. The canonical question has explicit requirement "
    "polarity={polarity}. For present, the fact must be visible; for absent, "
    "the fact must not be visible. Answer Yes when the requirement is "
    "satisfied and No when it is contradicted, missing, or not visibly "
    "supported. Output exactly one word, Yes or No, with no explanation or "
    "punctuation."
)
VQA_USER = (
    "Canonical atomic question: {question}\n"
    "Requirement polarity: {polarity}\n"
    "Answer only Yes or No."
)


def load_text(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def decomposer_messages(prompt: str) -> list[dict[str, str]]:
    """Build the V2.1 one-demonstration decomposition chat."""
    system = load_text("decomposer_system.txt").strip()
    template = load_text("user_template.txt")
    few_user = json.loads(load_text("few_shot_user.json"))
    few_assistant = json.loads(load_text("few_shot_assistant.json"))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message(template, few_user["prompt"])},
        {
            "role": "assistant",
            "content": json.dumps(
                few_assistant,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        },
        {"role": "user", "content": user_message(template, prompt)},
    ]


def user_message(template: str, prompt: str) -> str:
    if "{{PROMPT_JSON}}" not in template:
        raise ValueError("user template is missing {{PROMPT_JSON}}")
    payload = json.dumps({"prompt": prompt}, ensure_ascii=False, sort_keys=True)
    return template.replace("{{PROMPT_JSON}}", payload)


def vqa_messages(question: str, polarity: str) -> tuple[str, str]:
    """Return the released polarity-aware system and user text."""
    normalized = polarity.strip().lower()
    if normalized not in {"present", "absent"}:
        raise ValueError("polarity must be present or absent")
    system = VQA_SYSTEM.format(polarity=normalized)
    user = VQA_USER.format(question=question, polarity=normalized)
    prompt_system = load_text("vqa_system.txt").strip().format(polarity=normalized)
    prompt_user = load_text("vqa_user.txt").strip().format(
        question=question, polarity=normalized
    )
    if system != prompt_system or user != prompt_user:
        raise RuntimeError("VQA prompt files drifted from the released wording")
    return system, user


def prepare_image(path: Path, image_size: int = IMAGE_SIZE) -> Image.Image:
    """Flatten transparency onto white and resize with Lanczos."""
    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    image = background.convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    return image


def questions_from_generation(content: str) -> list[dict]:
    """Salvage questions and keep the fields VQA and aggregation read."""
    tuples = salvage_questions(content).decomposition["tuples"]
    rows = []
    for atom in tuples:
        question = " ".join(str(atom.get("question") or "").split())
        if not question:
            continue
        polarity = str(atom.get("polarity") or "present").strip().lower()
        if polarity not in {"present", "absent"}:
            polarity = "present"
        parents = []
        for value in atom.get("parents", []):
            if isinstance(value, int) and not isinstance(value, bool):
                parents.append(value)
        rows.append({
            "id": int(atom["id"]),
            "question": question,
            "polarity": polarity,
            "parents": parents,
        })
    if not rows:
        raise ValueError("decomposition produced no questions")
    return rows


def parent_index_lists(questions: list[dict]) -> list[list[int]]:
    """Convert 1-based salvage ids into indices for ``unique_ancestor_score``."""
    by_id = {int(question["id"]): index for index, question in enumerate(questions)}
    lists = []
    for question in questions:
        lists.append([
            by_id[parent]
            for parent in question["parents"]
            if parent in by_id
        ])
    return lists


def binary_probability(logprob_yes: float, logprob_no: float) -> float:
    delta = max(-80.0, min(80.0, logprob_no - logprob_yes))
    return 1.0 / (1.0 + math.exp(delta))


def _single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not one tokenizer token: {ids}")
    return ids[0]


def _generate_text(model, tokenizer, messages: list[dict], max_new_tokens: int) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    new_tokens = output[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _yes_no_probability(model, processor, image: Image.Image, question: str, polarity: str) -> float:
    system, user = vqa_messages(question, polarity)
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user},
            ],
        },
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[-1]
    yes_id = _single_token_id(processor.tokenizer, "Yes")
    no_id = _single_token_id(processor.tokenizer, "No")

    def restrict(input_ids, scores):
        masked = scores.clone()
        masked.fill_(float("-inf"))
        masked[:, yes_id] = scores[:, yes_id]
        masked[:, no_id] = scores[:, no_id]
        return masked

    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=1,
        logits_processor=[restrict],
        return_dict_in_generate=True,
        output_scores=True,
    )
    if output.sequences.shape[-1] != prompt_length + 1:
        raise RuntimeError("VQA did not generate exactly one token")
    scores = output.scores[0][0]
    return binary_probability(float(scores[yes_id]), float(scores[no_id]))


def _decompose(prompt, model, tokenizer, max_new_tokens):
    content = _generate_text(
        model, tokenizer, decomposer_messages(prompt), max_new_tokens,
    )
    return questions_from_generation(content)


def score_prompt_and_image(
    prompt: str,
    image_path: Path,
    decomposer,
    decomposer_tokenizer,
    vqa_model,
    vqa_processor,
    max_new_tokens: int = DECOMPOSER_MAX_NEW_TOKENS,
) -> dict:
    """Return the SVGFaith-Score and the per-question probabilities."""
    questions = _decompose(prompt, decomposer, decomposer_tokenizer, max_new_tokens)
    return _score_questions(questions, image_path, vqa_model, vqa_processor)


def _score_questions(questions, image_path, vqa_model, vqa_processor):
    image = prepare_image(image_path)
    probabilities = [
        _yes_no_probability(
            vqa_model,
            vqa_processor,
            image,
            question["question"],
            question["polarity"],
        )
        for question in questions
    ]
    score = unique_ancestor_score(
        probabilities,
        parent_index_lists(questions),
        alpha=0.5,
    )
    return {
        "score": score,
        "questions": [
            {**question, "parents": list(question["parents"]), "probability": probability}
            for question, probability in zip(questions, probabilities)
        ],
    }


def _load_pair(model_id: str, processor: bool):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.to(device).eval()
    if processor:
        reader = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    else:
        reader = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    return model, reader


class SVGFaith:
    """Reuse a scorer across calls. By default only one checkpoint is held at a time.

    Each call processes all distinct prompts before visual verification. The
    bounded LRU stores question graphs, never images or scores. Set
    keep_resident=True to retain both models when memory permits.
    """

    def __init__(
        self,
        decomposer: str = DECOMPOSER_ID,
        vqa: str = VQA_ID,
        *,
        max_new_tokens: int = DECOMPOSER_MAX_NEW_TOKENS,
        cache_size: int = 256,
        keep_resident: bool = False,
    ):
        if max_new_tokens < 1 or cache_size < 0:
            raise ValueError("max_new_tokens must be positive and cache_size nonnegative")
        self._ids = (decomposer, vqa)
        self._max_new_tokens = max_new_tokens
        self._cache_size = cache_size
        self._keep_resident = keep_resident
        self._cache = OrderedDict()
        self._models = {}

    def _pair(self, *, visual: bool):
        if visual not in self._models:
            if not self._keep_resident:
                self._models.clear()
            self._models[visual] = _load_pair(self._ids[int(visual)], processor=visual)
        return self._models[visual]

    def clear_cache(self):
        """Forget cached question graphs."""
        self._cache.clear()

    def close(self):
        """Release references to both checkpoints and all cached prompts."""
        self._models.clear()
        self.clear_cache()

    def _questions(self, prompt):
        if prompt in self._cache:
            self._cache.move_to_end(prompt)
            return self._cache[prompt]
        graph = _decompose(prompt, *self._pair(visual=False), self._max_new_tokens)
        if self._cache_size:
            self._cache[prompt] = graph
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return graph

    def score(self, prompts, images, *, return_details: bool = False):
        """Score a string/path pair or two equal-length iterables, preserving order.

        Returns a float or list of floats. With return_details=True each float
        is replaced by a dict with score and questions. Invalid inputs raise.
        """
        single = isinstance(prompts, str)
        if single != isinstance(images, (str, PathLike)):
            raise TypeError("pass one prompt and path, or two sequences")
        texts = [prompts] if single else list(prompts)
        paths = [images] if single else list(images)
        if len(texts) != len(paths):
            raise ValueError("prompts and images must have equal length")
        for index, (text, path) in enumerate(zip(texts, paths)):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"invalid prompt at index {index}")
            if not isinstance(path, (str, PathLike)):
                raise TypeError(f"expected image path at index {index}")
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        graphs = {text: self._questions(text) for text in dict.fromkeys(texts)}
        results = []
        for text, path in zip(texts, paths):
            result = _score_questions(graphs[text], Path(path), *self._pair(visual=True))
            results.append(result if return_details else result["score"])
        return results[0] if single else results


def _read_batch(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "image")
            ):
                raise ValueError(f"{path}:{line_number}: expected prompt and image strings")
            if "score" in row or "questions" in row:
                raise ValueError(f"{path}:{line_number}: score and questions are reserved")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no input rows")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--input", type=Path, help="JSONL with prompt and image fields")
    parser.add_argument("--image", type=Path, help="Rendered PNG or JPEG for --prompt")
    parser.add_argument("--output", type=Path, help="New output file (default: stdout)")
    parser.add_argument("--decomposer", default=DECOMPOSER_ID)
    parser.add_argument("--vqa", default=VQA_ID)
    parser.add_argument("--max-new-tokens", type=int, default=DECOMPOSER_MAX_NEW_TOKENS)
    args = parser.parse_args()
    if (args.prompt is None) != (args.image is None):
        parser.error("use --prompt and --image together, or --input alone")
    if args.output and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    metric = SVGFaith(args.decomposer, args.vqa, max_new_tokens=args.max_new_tokens)
    try:
        if args.input is None:
            result = metric.score(args.prompt, args.image, return_details=True)
            output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        else:
            rows = _read_batch(args.input)
            results = metric.score(
                [row["prompt"] for row in rows],
                [args.input.parent / row["image"] for row in rows],
                return_details=True,
            )
            output = "".join(
                json.dumps({**row, **result}, ensure_ascii=False) + "\n"
                for row, result in zip(rows, results)
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(output)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
