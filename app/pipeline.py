"""The composition pipeline: the visitor's inputs become a brief, a plan, a score and audio.

understanding (Claude's `interpret`, or the built-in text and image readers, plus the
reference and hummed-melody analysis) -> merge_parts -> composing (Claude's `produce`, or
`plan_procedural`) -> expand_plan -> the renderer -> score.json, brief.json, report.json.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from app.composer.agent import ClaudeProducer, LLMError
from app.composer.brief import BriefPart, SongBrief, merge_parts
from app.composer.procedural import expand_plan, plan_procedural
from app.composer.score import validate_score
from app.ingest.image import image_part
from app.ingest.melody import melody_part
from app.ingest.reference import reference_part
from app.ingest.text import parse_text
from app.render.quality import current_quality
from app.render.renderer import DSPRenderer, Renderer
from app.tools import AudioLoadError

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]

IMAGE_UNREADABLE = "image ignored: not a readable image"
IMAGE_TOO_LARGE = "image ignored: too large"
MELODY_NO_PITCH = "melody ignored: no clear pitch"
_LLM_PREFIX = "Claude request failed: "
# Overall progress: understanding and composing take the first fifth, rendering the rest.
_COMPOSING_AT, _RENDER_FROM, _RENDER_SPAN = 0.1, 0.2, 0.78


class InputError(ValueError):
    """An upload could not be used; the message names it and is safe to show the visitor."""


@dataclass(repr=False)
class ComposeInputs:
    """What the visitor sent. `api_key` is theirs: it is dropped as soon as composing ends."""

    text: str
    duration_s: int
    seed: int
    reference: Path | None
    melody: Path | None
    image: Path | None
    api_key: str | None = None

    def __repr__(self) -> str:
        shown = ", ".join(
            f"{f.name}={'***' if f.name == 'api_key' and self.api_key else getattr(self, f.name)!r}"
            for f in fields(self))
        return f"ComposeInputs({shown})"


def _category(exc: LLMError) -> str:
    """'authentication' from 'Claude request failed: authentication'."""
    return str(exc).removeprefix(_LLM_PREFIX)


def _builtin_reading(text: str, image: Path | None, notes: list[str]) -> list[BriefPart]:
    parts = [parse_text(text)]
    if image is not None:
        try:
            parts.append(image_part(image))
        except ValueError:
            notes.append(IMAGE_UNREADABLE)
    return parts


def _read_text_and_image(inputs: ComposeInputs, producer: Any,
                         notes: list[str]) -> list[BriefPart]:
    """Claude reads the text and the image when there is a key; the built-in readers otherwise
    or when Claude fails. An image Claude cannot take is dropped and the text read alone."""
    image = inputs.image
    if producer is not None:
        try:
            try:
                return producer.interpret(inputs.text, image)
            except ValueError:
                notes.append(IMAGE_UNREADABLE)
            except LLMError as exc:
                if str(exc) != "image too large":
                    raise
                notes.append(IMAGE_TOO_LARGE)
            image = None
            return producer.interpret(inputs.text, None)
        except LLMError as exc:
            notes.append(f"Claude unavailable ({_category(exc)}); used the built-in interpreter")
    return _builtin_reading(inputs.text, image, notes)


def _understand(inputs: ComposeInputs, producer: Any,
                notes: list[str]) -> tuple[list[BriefPart], dict[str, dict]]:
    """Brief parts from every input, and what was measured in the uploads (for Claude)."""
    parts = _read_text_and_image(inputs, producer, notes)
    measured: list[BriefPart] = []
    bpm_hint = None
    if inputs.reference is not None:
        try:
            reference = reference_part(inputs.reference)
        except AudioLoadError:
            raise InputError("Could not read the reference file") from None
        bpm_hint = reference.fields.get("bpm")
        measured.append(reference)
    if inputs.melody is not None:
        try:
            melody = melody_part(inputs.melody, bpm_hint)
        except AudioLoadError:
            raise InputError("Could not read the melody recording") from None
        if melody is None:
            notes.append(MELODY_NO_PITCH)
        else:
            measured.append(melody)
    analysis = {p.source: p.fields for p in measured + [p for p in parts if p.source == "image"]}
    return parts + measured, analysis


def _compose(brief: SongBrief, producer: Any, kb: Any, analysis: dict) -> tuple[Any, str]:
    if producer is not None:
        try:
            return producer.produce(brief, kb, analysis), "claude"
        except LLMError as exc:
            brief.notes.append(f"Claude unavailable ({_category(exc)}); used the built-in composer")
    return plan_procedural(brief, kb), "procedural"


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def run_pipeline(inputs: ComposeInputs, out_dir: Path, progress: Progress, *, kb: Any,
                 producer_factory: Callable[[str], Any] = ClaudeProducer,
                 renderer: Renderer | None = None) -> dict[str, Any]:
    """Compose and render one song into `out_dir`.

    Stages reported through `progress(stage, fraction)` (fraction of the whole job, rising):
    "understanding", "composing", the renderer's own ("rendering:<track>", "mixing",
    "mastering", "encoding") and "done".

    With `inputs.api_key`, Claude (`producer_factory(key)`) reads the text and image and
    plans the song; any LLMError falls back to the built-in reader or composer, with a note.
    The key is cleared from `inputs` when composing ends, even if it fails. Reference and
    melody uploads are always analysed here (the reference tempo is the melody's tempo
    hint); one that cannot be decoded raises InputError naming it. An unreadable image or
    a hum with no clear pitch is skipped with a note.

    Writes score.json, brief.json and report.json next to the renderer's files and returns
    {"brief", "plan_engine": "claude" | "procedural", "notes", "files" (names relative to
    out_dir), "report" (the renderer's), "timings" (seconds per stage and in total)}.

    Time: nothing here enforces the 300 s budget for a 90 s song. It is bounded by the
    producer's own deadlines (45 s for interpret, 150 s for produce, the plan falling back
    to the procedural planner when they run out) plus the render, whose cost is set by the
    quality profile (RENDER_QUALITY=lite when a full render does not fit).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    notes: list[str] = []
    producer = None
    try:
        progress("understanding", 0.0)
        if inputs.api_key:
            producer = producer_factory(inputs.api_key)
        parts, analysis = _understand(inputs, producer, notes)
        brief = merge_parts(parts, inputs.duration_s, inputs.seed)
        brief.notes[:0] = notes
        timings["understanding"] = time.perf_counter() - started

        progress("composing", _COMPOSING_AT)
        plan, engine = _compose(brief, producer, kb, analysis)
    finally:
        inputs.api_key = None
        producer = None
    score, fixes = validate_score(expand_plan(plan, brief))
    if fixes:
        log.info("score corrected: %d fix(es)", len(fixes))
    timings["composing"] = time.perf_counter() - started - timings["understanding"]

    renderer = renderer or DSPRenderer(current_quality())
    rendered_from = time.perf_counter()
    result = renderer.render(
        score, out_dir,
        lambda stage, fraction: progress(stage, _RENDER_FROM + _RENDER_SPAN * fraction))
    timings["rendering"] = time.perf_counter() - rendered_from

    brief_dict = brief.to_dict()
    _write_json(out_dir / "score.json", score.to_dict())
    _write_json(out_dir / "brief.json", brief_dict)
    _write_json(out_dir / "report.json", result.report)

    def rel(path: Path) -> str:
        return Path(path).relative_to(out_dir).as_posix()

    files = {"mix_wav": rel(result.mix_wav), "mix_mp3": rel(result.mix_mp3),
             "premaster": rel(result.premaster_flac),
             "stems": {tid: rel(p) for tid, p in result.stems.items()},
             "score": "score.json", "report": "report.json", "brief": "brief.json"}
    timings["total"] = time.perf_counter() - started
    progress("done", 1.0)
    return {"brief": brief_dict, "plan_engine": engine, "notes": list(brief.notes),
            "files": files, "report": result.report,
            "timings": {k: round(v, 2) for k, v in timings.items()}}
