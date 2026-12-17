"""Exact Python port of `crates/embed/src/chunk.rs` + `crates/graph/src/semantic.rs` chunk augmentation.

Used to build CodeSage-identical semantic chunks for Step 3 training repositories
from CPU-only structural indexes (`codesage index --no-semantic`), keeping GPU
embedding off the local workstation.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1500
DEFAULT_MIN_CHUNK_SIZE = 350
DEFAULT_CHUNK_OVERLAP = 200
LITERAL_DATA_SHARE = 0.35
SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass
class TextChunk:
    text: str
    start_line: int
    end_line: int


def _is_literal_data(text: str) -> bool:
    raw = text.encode("utf-8")
    if not raw:
        return False
    literal = sum(1 for b in raw if (48 <= b <= 57) or b == 44)
    return literal > LITERAL_DATA_SHARE * len(raw)


def _split_keeping_offsets(text: str, sep: str) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    start = 0
    sep_len = len(sep)
    n = len(text)
    while start < n:
        idx = text.find(sep, start)
        if idx == -1:
            parts.append((start, n))
            break
        end = idx + sep_len
        if start < end:
            parts.append((start, end))
        start = end
    return parts


def _split_recursive(text: str, max_size: int, sep_idx: int) -> list[list[int]]:
    if len(text) <= max_size:
        return [[0, len(text)]]

    if sep_idx >= len(SEPARATORS):
        return [[pos, min(pos + max_size, len(text))] for pos in range(0, len(text), max_size)]

    parts = _split_keeping_offsets(text, SEPARATORS[sep_idx])
    segments: list[list[int]] = []
    cur_start = 0
    cur_end = 0
    cur_len = 0

    for part_start, part_end in parts:
        part_len = part_end - part_start
        cand_len = part_len if cur_start == cur_end else (cur_len + part_len)
        if cand_len <= max_size:
            cur_end = part_end
            cur_len = cand_len
        else:
            if cur_start < cur_end:
                segments.append([cur_start, cur_end])
            if part_len > max_size:
                sub = _split_recursive(text[part_start:part_end], max_size, sep_idx + 1)
                for s_start, s_end in sub:
                    segments.append([part_start + s_start, part_start + s_end])
                cur_start = part_end
                cur_end = part_end
                cur_len = 0
            else:
                cur_start = part_start
                cur_end = part_end
                cur_len = part_len

    if cur_start < cur_end:
        segments.append([cur_start, cur_end])
    return segments


def _merge_small(segments: list[list[int]], min_size: int, max_size: int) -> list[list[int]]:
    if not segments:
        return segments
    merged: list[list[int]] = []
    for seg in segments:
        seg_len = seg[1] - seg[0]
        if merged:
            last = merged[-1]
            last_len = last[1] - last[0]
            if (last_len < min_size or seg_len < min_size) and (last_len + seg_len <= max_size):
                last[1] = seg[1]
                continue
        merged.append([seg[0], seg[1]])

    if len(merged) > 1:
        last_len = merged[-1][1] - merged[-1][0]
        prev_len = merged[-2][1] - merged[-2][0]
        if last_len < min_size and (prev_len + last_len <= max_size):
            merged[-2][1] = merged[-1][1]
            merged.pop()
    return merged


def _find_line_boundary_after(text: str, pos: int) -> int:
    if pos == 0:
        return 0
    off = text.find("\n", pos)
    if off == -1:
        return pos
    nl = off + 1
    return nl if nl < len(text) else pos


def _apply_overlap(segments: list[list[int]], text: str, overlap: int, chunk_size: int) -> None:
    if len(segments) < 2 or overlap == 0:
        return
    for i in range(1, len(segments)):
        prev_end = segments[i - 1][1]
        target_start = max(0, prev_end - overlap)
        new_start = _find_line_boundary_after(text, target_start)
        min_start = max(0, segments[i][1] - chunk_size)
        new_start = max(new_start, min_start)
        if new_start < segments[i][0]:
            segments[i][0] = new_start


def chunk_text(
    content: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    if not content:
        return []
    chunk_size = max(1, chunk_size)
    raw = _split_recursive(content, chunk_size, 0)
    merged = _merge_small(raw, min_chunk_size, chunk_size)
    _apply_overlap(merged, content, overlap, chunk_size)

    newline_offsets = [i for i, ch in enumerate(content) if ch == "\n"]

    def line_at(pos: int) -> int:
        return 1 + bisect.bisect_left(newline_offsets, pos)

    out: list[TextChunk] = []
    for start, end in merged:
        snippet = content[start:end]
        if _is_literal_data(snippet):
            continue
        start_line = line_at(start)
        count_end = end - 1 if (end > start and content[end - 1] == "\n") else end
        end_line = line_at(count_end)
        out.append(TextChunk(text=snippet, start_line=start_line, end_line=end_line))
    return out


def should_augment(language: str) -> bool:
    return language.lower() not in ("c", "rust")


def augment_chunk_text(
    file_path: str,
    language: str,
    chunk: TextChunk,
    file_symbols: list[dict],
) -> str:
    """Match `crates/graph/src/semantic.rs::augment_chunks`."""
    if not should_augment(language):
        return chunk.text
    lines = [f"# {file_path}"]
    for sym in file_symbols:
        ls = int(sym["line_start"])
        le = int(sym["line_end"])
        if ls <= chunk.end_line and le >= chunk.start_line:
            name = sym["name"]
            qname = sym["qualified_name"]
            kind = sym["kind"]
            display = qname if (qname and qname != name) else name
            lines.append(f"# {display} ({kind})")
    return "\n".join(lines) + "\n" + chunk.text
