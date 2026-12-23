"""Local query/evidence relevance; neither entailment nor truth verification."""

import math
import threading
import time
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

import structlog

from src.api.config import settings
from src.memory.tokens import count as count_tokens

logger = structlog.get_logger("ice.retrieval.reranker")
INSTRUCTION = (
    "Given a question or task, retrieve memories that provide evidence useful "
    "for answering it. Related topic alone is insufficient. Historical or "
    "negative facts can be relevant."
)
# Z2 F22 (2026-10-31): "related topic alone is insufficient" may push down the turns a broad question
# ("list everything about my saga") asks to recall. One instruction for every question — the switch is
# never chosen from a question's wording (CLAUDE.md: no decision may depend on how a thing is written).
INSTRUCTIONS = {
    "strict": INSTRUCTION,
    "topical": ("Given a question or task, retrieve memories that provide evidence useful for answering "
                "it, including memories about the people, things or topics it asks to recall, list or "
                "summarise. Historical or negative facts can be relevant."),
}


def instruction():
    return INSTRUCTIONS[settings.retrieval_rerank_instruction]
_lock = threading.Lock()
_model = None
_model_key = None
_retry_after = 0.0


def score_pairs(pairs):
    """Score complete inputs using cached weights; serialize GPU model access."""
    global _model, _model_key, _retry_after
    import torch
    from sentence_transformers import CrossEncoder

    from src.memory.embedder import resolve_device

    key = (
        settings.retrieval_rerank_model,
        settings.retrieval_rerank_revision,
        settings.retrieval_rerank_device,
        settings.retrieval_rerank_instruction,
    )
    with _lock:
        if _model_key != key:
            _model = None
            _retry_after = 0.0
            _model_key = key
        device = resolve_device(settings.retrieval_rerank_device)
        if _model is None:
            if time.monotonic() < _retry_after:
                raise RuntimeError("reranker load retry cooling down")
            try:
                _model = CrossEncoder(
                    settings.retrieval_rerank_model,
                    revision=settings.retrieval_rerank_revision,
                    local_files_only=True,
                    trust_remote_code=False,
                    device="cpu",
                    model_kwargs={
                        "dtype": torch.float16
                        if device.startswith("cuda")
                        else torch.float32
                    },
                    prompts={"ice": instruction()},
                    default_prompt_name="ice",
                )
                logger.info(
                    "reranker_loaded", model=key[0], revision=key[1], device=device
                )
            except Exception:
                _retry_after = time.monotonic() + 60
                raise

        try:
            scores = [None] * len(pairs)
            limit = settings.retrieval_rerank_max_tokens

            def prepared(pair, owner):
                # The exact inference template must fit: tokenizing raw strings
                # alone misses the instruction/chat wrapper.
                ids = _model.preprocess([pair], prompt=instruction(),
                                        processing_kwargs={"text": {"truncation": False}})["input_ids"]
                return _Unit(ids.shape[-1], ids, pair, owner)

            # Audit A4 (2026-10-15): an over-bound passage used to stay
            # unscored and was appended after every scored one, so the
            # longest (often densest) memories always ranked last. It is now
            # scored by its best window: every window is read, none is
            # credited for text the model did not see.
            units = []
            for index, pair in enumerate(pairs):
                unit = prepared(pair, index)
                if unit.size <= limit:
                    units.append(unit)
                    continue
                windows = _windows(pair, lambda p: prepared(p, index).size <= limit)
                if not windows:
                    logger.warning("retrieval_rerank_pair_unscored",
                                   reason="no_window_fits_token_bound")
                    continue
                logger.info("retrieval_rerank_pair_windowed", windows=len(windows))
                units.extend(prepared(window, index) for window in windows)
            for batch in _batches(units, settings.retrieval_rerank_batch_size * limit):
                for unit, value in zip(batch, _score_or_split(batch, device), strict=True):
                    known = scores[unit.owner]
                    scores[unit.owner] = value if known is None else max(known, value)
            return scores
        finally:
            if device.startswith("cuda"):
                # Retrieval precedes generation. Retain the cached weights in
                # RAM, but return GPU residency to the answering model.
                _model.to("cpu")
                torch.cuda.empty_cache()


class _Unit(NamedTuple):
    """One text the model reads: a whole passage, or a window of one too long to read at once."""
    size: int
    ids: object
    pair: tuple
    owner: int          # which of the asked pairs its score belongs to


def _batches(units, room):
    """Longest first, passages of like length together, as many as fill `room` tokens once padded.

    A fixed number at a time left most of the card idle: a batch is padded to its longest passage, and a
    typical memory is several times shorter than the longest one allowed. `room` is what the largest fixed
    batch could already take, so the most memory it can use is the same.
    """
    batch = []
    for unit in sorted(units, key=lambda u: u.size, reverse=True):
        if batch and batch[0].size * (len(batch) + 1) > room:
            yield batch
            batch = []
        batch.append(unit)
    if batch:
        yield batch


def _score_or_split(batch, device):
    """The batch's scores; when the card has no room for it, the same texts in two halves.

    Another program can take the card's memory at any moment. Giving up at once left the whole question in its search
    order (2026-12-08: 50 of 1,619 questions in one evaluation); each text is scored alone, so a smaller batch asks the same.
    """
    import torch

    try:
        return _score_batch(batch, device)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    # Outside the handler: the exception holds on to the tensors of the pass that failed.
    torch.cuda.empty_cache()
    logger.warning("retrieval_rerank_batch_split", reason="OutOfMemoryError", texts=len(batch))
    half = len(batch) // 2
    return _score_or_split(batch[:half], device) + _score_or_split(batch[half:], device)


def _score_batch(batch, device):
    """The model's yes-minus-no for each text, read at its last real token.

    The filler goes after the text. The model reads left to right, so nothing before the filler can see it and no
    mask is needed; with a mask the card falls back to a slower way of doing the same sums.
    """
    import torch

    _model.to(device).eval()
    network, answer = _model[0].model, _model[1]
    ids = torch.zeros((len(batch), batch[0].size), dtype=torch.long)
    for row, unit in enumerate(batch):
        ids[row, :unit.size] = unit.ids[0]
    with torch.inference_mode():
        read = network.model(input_ids=ids.to(device), use_cache=False).last_hidden_state
        last = read[torch.arange(len(batch)), torch.tensor([unit.size - 1 for unit in batch])]
        yes, no = network.lm_head(last)[:, [answer.true_token_id, answer.false_token_id]].float().unbind(1)
        return (yes - no).tolist()


def candidate_pool(fragments, cap):
    """Let each source family compete under the existing overall input cap."""
    if cap < 1:
        raise ValueError('reranker candidate cap must be positive')
    if len(fragments) <= cap:
        return fragments
    selected, families = set(), set()
    for index, fragment in enumerate(fragments):
        if fragment.source_type not in families:
            selected.add(index)
            families.add(fragment.source_type)
            if len(selected) == cap:
                break
    for index in range(len(fragments)):
        if len(selected) >= cap:
            break
        selected.add(index)
    return [fragments[index] for index in sorted(selected)]


def _windows(pair, fits):
    """Overlapping passage windows that each fit with the query and template.

    Character windows halve until every window fits; a quarter overlaps the
    next, so evidence on a boundary is read whole by one of them.
    """
    query, passage = pair
    size = max(1, len(passage) // 2)
    while size >= 64:
        step = max(1, size - size // 4)
        starts = range(0, max(1, len(passage) - size + step), step)
        windows = [(query, passage[a:a + size]) for a in starts if passage[a:a + size].strip()]
        if windows and all(fits(w) for w in windows):
            return windows
        size //= 2
    return []


def rerank(query, fragments, scorer=None):
    """Return (ranked fragments, succeeded); failures retain the entire input.

    Each eligible representation competes using its own score. An alternative
    can replace the primary text, but only shorter scored alternatives remain
    available for downstream budget degradation. Provenance is preserved.
    """
    if not settings.retrieval_rerank_enabled or not fragments or not query:
        return fragments, False
    start = time.monotonic()
    try:
        candidates = candidate_pool(fragments, settings.retrieval_rerank_candidates)
        # Z2 F17: "best_score" lets a shorter form out-score the text choose_representation picked —
        # on B the policy then had no visible effect (~50% summaries whatever it preferred).
        # "policy" scores only the picked text; the shorter forms stay for budget degradation.
        policy = settings.retrieval_rerank_representation == "policy"
        variants = [
            [f.rerank_text] if f.rerank_text else [f.text] if policy else list(
                dict.fromkeys(t for t in (f.text, f.degrade_text, f.abstract_text) if t)
            )
            for f in candidates
        ]
        pairs = [(query, t) for texts in variants for t in texts]
        scores = list((scorer or score_pairs)(pairs))
        if len(scores) != len(pairs) or any(
            s is not None and not math.isfinite(float(s)) for s in scores
        ):
            raise ValueError("reranker returned invalid scores")
        if all(s is None for s in scores):
            return fragments, False
        output, unscored, offset = [], [], 0
        for fragment, texts in zip(candidates, variants):
            values = scores[offset:offset + len(texts)]
            for text, value in zip(texts, values):
                if value is None and fragment.rerank_text:
                    unscored.append(replace(fragment, rerank_text=None))
                elif value is None:
                    unscored.append(replace(fragment, text=text,
                        token_count=count_tokens(text), degrade_text=None, abstract_text=None,
                        covers_entire_source=fragment.covers_entire_source and text == fragment.text))
            ranked = sorted(
                ((t, s) for t, s in zip(texts, values) if s is not None),
                key=lambda p: (-p[1], count_tokens(p[0])),
            )
            offset += len(texts)
            floor = settings.retrieval_rerank_min_score
            ranked = [(t, float(s)) for t, s in ranked if floor is None or s >= floor]
            if not ranked:
                continue
            primary, score = ranked[0]
            if fragment.rerank_text:         # judged by its nearest pieces, given to the model whole
                output.append(replace(fragment, score=score))
                continue
            margin = settings.retrieval_rerank_original_margin
            if margin and primary != fragment.text:
                # Z2 F14: a summary/abstract stands in for the turn's own text only when it
                # scores clearly better; it was faithful but complete on ~63% of B/C turns.
                own = next((s for t, s in ranked if t == fragment.text), None)
                if own is not None and score - own <= margin:
                    primary, score = fragment.text, own
            tokens = count_tokens(primary)
            alternatives = ([t for t in (fragment.degrade_text, fragment.abstract_text) if t] if policy
                            else [t for t, s in ranked if t != primary and count_tokens(t) < tokens])
            output.append(
                replace(
                    fragment,
                    text=primary,
                    score=score,
                    token_count=tokens,
                    degrade_text=alternatives[0] if alternatives else None,
                    abstract_text=alternatives[1] if len(alternatives) > 1 else None,
                    covers_entire_source=fragment.covers_entire_source and primary == fragment.text,
                )
            )
        output.sort(key=lambda f: f.score, reverse=True)
        again = [i for i, f in enumerate(output) if f.rerank_text][:settings.retrieval_rerank_whole_top]
        if again:
            whole = list((scorer or score_pairs)([(query, output[i].text) for i in again]))
            for i, value in zip(again, whole, strict=True):
                if value is not None and math.isfinite(float(value)):
                    output[i] = replace(output[i], score=float(value))
            # A few good sentences score above the exchange they come from, so one not read whole stays below all that were.
            floor = min(output[i].score for i in again)
            output = [replace(f, score=min(f.score, floor)) if f.rerank_text and i not in again else f for i, f in enumerate(output)]
            output.sort(key=lambda f: f.score, reverse=True)
        output = [replace(f, rerank_text=None) if f.rerank_text else f for f in output]
        output.extend(unscored)
        kept = []
        if settings.retrieval_rerank_keep_unranked and settings.retrieval_rerank_min_score is None:
            # Z2 F2: candidates past the cap stay, behind every reranked one and in fusion
            # order; their fusion scores are on another scale, so they sit below the lowest.
            # Under a relevance floor they were never shown to pass it, so they are not kept.
            pooled = {id(f) for f in candidates}
            floor = min((f.score for f in output), default=0.0) - 1.0
            kept = [replace(f, score=floor - i * 1e-6)
                    for i, f in enumerate(f for f in fragments if id(f) not in pooled)]
            output.extend(kept)
        logger.info(
            "retrieval_reranked",
            candidates=len(candidates),
            omitted_by_cap=max(0, len(fragments) - len(candidates) - len(kept)),
            kept_unranked=len(kept),
            pool_method='family_representative_v1',
            available_families=dict(Counter(f.source_type for f in fragments)),
            pool_families=dict(Counter(f.source_type for f in candidates)),
            pairs=len(pairs),
            scored=len(output) - len(unscored),
            unscored_fallbacks=len(unscored),
            elapsed_ms=round((time.monotonic() - start) * 1000, 1),
        )
        return output, True
    except Exception as err:
        # No query, memory text, or provider error payload in logs.
        logger.warning(
            "retrieval_rerank_degraded",
            reason=type(err).__name__,
            candidates=len(fragments),
        )
        return fragments, False
