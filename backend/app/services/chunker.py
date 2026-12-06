import re
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.services.ingester import ExtractedFile

_BOUNDARY_RE = re.compile(
    r"^\s*(?:$|def |async def |class |export |function |async function |func |struct |impl |interface |type |public |private )"
)


@dataclass(frozen=True)
class CodeChunkData:
    file_path: str
    language: str
    start_line: int
    end_line: int
    content: str
    char_count: int


def chunk_source_file(
    extracted: ExtractedFile,
    *,
    max_lines: int = 100,
    overlap_lines: int = 15,
    max_chars: int = 3500,
) -> list[CodeChunkData]:
    """Split a source file into line-numbered chunks while preserving exact line ranges."""
    lines = extracted.content.splitlines()
    if not lines:
        return []

    max_lines = max(10, max_lines)
    overlap_lines = max(0, min(overlap_lines, max_lines // 2))
    max_chars = max(500, max_chars)

    chunks: list[CodeChunkData] = []
    total_lines = len(lines)
    start_idx = 0

    while start_idx < total_lines:
        char_count = 0
        end_idx = start_idx

        while end_idx < total_lines and (end_idx - start_idx) < max_lines:
            next_line_len = len(lines[end_idx]) + 1
            if end_idx > start_idx and (char_count + next_line_len) > max_chars:
                break
            char_count += next_line_len
            end_idx += 1

        # If we stopped mid-file, try to snap to a nearby natural code boundary
        if end_idx < total_lines:
            window_len = end_idx - start_idx
            min_split = start_idx + max(1, int(window_len * 0.6))
            for candidate in range(end_idx, min_split, -1):
                if _BOUNDARY_RE.match(lines[candidate - 1]):
                    end_idx = candidate
                    break

        chunk_text = "\n".join(lines[start_idx:end_idx])
        if chunk_text.strip():
            chunks.append(
                CodeChunkData(
                    file_path=extracted.path,
                    language=extracted.language,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    content=chunk_text,
                    char_count=len(chunk_text),
                )
            )

        if end_idx >= total_lines:
            break

        next_start = max(start_idx + 1, end_idx - overlap_lines)
        start_idx = next_start

    return chunks


def chunk_repository_files(
    files: list[ExtractedFile], settings: Settings | None = None
) -> list[CodeChunkData]:
    cfg = settings or get_settings()
    all_chunks: list[CodeChunkData] = []
    for f in files:
        all_chunks.extend(
            chunk_source_file(
                f,
                max_lines=cfg.chunk_max_lines,
                overlap_lines=cfg.chunk_overlap_lines,
                max_chars=cfg.chunk_max_chars,
            )
        )
    return all_chunks
