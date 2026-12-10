from pathlib import Path
from datetime import datetime, timezone
from typing import Any
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


MAX_WORDS = 460
MAX_DURATION_SECONDS = 160.0

PAUSE_THRESHOLD_SECONDS = 5.0
MIN_WORDS_BEFORE_PAUSE = 100

OVERLAP_SEGMENTS = 1


def update_video_metadata(
    video_id: str,
    chunk_info: dict[str, Any]
) -> None:
    """
    Обновляет metadata.json информацией о чанках.
    """

    metadata_path = VIDEOS_DIR / video_id / "metadata.json"

    if not metadata_path.exists():
        return

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    metadata.setdefault("preprocessing", {})
    metadata["preprocessing"].update(chunk_info)

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


def format_timestamp(seconds: float) -> str:
    """
    Преобразует секунды в формат ЧЧ:ММ:СС.
    """

    total_seconds = int(seconds)

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds_part = total_seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds_part:02d}"
    )


def load_cleaned_transcript(
    video_id: str
) -> dict[str, Any]:
    """
    Загружает предварительно обработанную транскрибацию.
    """

    transcript_path = (
        TRANSCRIPTS_DIR
        / video_id
        / "cleaned_transcript.json"
    )

    if not transcript_path.is_file():
        raise FileNotFoundError(
            "Обработанная транскрибация не найдена. "
            "Сначала необходимо выполнить preprocess_transcript()."
        )

    return json.loads(
        transcript_path.read_text(encoding="utf-8")
    )


def split_into_groups(
    segments: list[dict[str, Any]],
    max_words: int,
    max_duration_seconds: float,
    pause_threshold_seconds: float,
    min_words_before_pause: int
) -> list[dict[str, Any]]:
    """
    Разделяет последовательность сегментов на основные группы.

    Каждая группа содержит соседние сегменты Whisper.
    """

    groups = []

    current_segments = []
    current_words = 0

    current_split_reason = "start"

    for segment in segments:

        split_reason = None

        if current_segments:

            candidate_words = (
                current_words + segment["word_count"]
            )

            candidate_duration = (
                segment["end"] - current_segments[0]["start"]
            )

            gap = (
                segment["start"] - current_segments[-1]["end"]
            )

            if candidate_words > max_words:
                split_reason = "max_words"

            elif candidate_duration > max_duration_seconds:
                split_reason = "max_duration"

            elif (
                gap >= pause_threshold_seconds
                and current_words >= min_words_before_pause
            ):
                split_reason = "pause"

        if split_reason:

            groups.append({
                "segments": current_segments,
                "split_reason_before": current_split_reason
            })

            current_segments = []
            current_words = 0

            current_split_reason = split_reason

        current_segments.append(segment)
        current_words += segment["word_count"]

    if current_segments:

        groups.append({
            "segments": current_segments,
            "split_reason_before": current_split_reason
        })

    return groups


def build_chunks(
    groups: list[dict[str, Any]],
    video_id: str,
    overlap_segments: int = 1
) -> list[dict[str, Any]]:
    """
    Формирует итоговые чанки.

    Добавляет последние сегменты предыдущей группы
    в начало следующего чанка для сохранения контекста.
    """

    chunks = []

    for index, group in enumerate(groups):

        core_segments = group["segments"]

        context_segments = []

        if index > 0 and overlap_segments > 0:

            previous_segments = groups[index - 1]["segments"]

            context_segments = previous_segments[
                -overlap_segments:
            ]

        all_segments = context_segments + core_segments

        text = " ".join(
            segment["text"]
            for segment in all_segments
        )

        core_word_count = sum(
            segment["word_count"]
            for segment in core_segments
        )

        total_word_count = sum(
            segment["word_count"]
            for segment in all_segments
        )

        start = all_segments[0]["start"]
        end = all_segments[-1]["end"]

        chunk_id = f"{video_id}_chunk_{index + 1:04d}"

        chunk = {
            "chunk_id": chunk_id,
            "index": index + 1,

            "start": round(start, 3),
            "end": round(end, 3),

            "duration_seconds": round(
                max(0.0, end - start), 3
            ),

            "text": text,

            "core_segment_ids": [
                segment["id"]
                for segment in core_segments
            ],

            "overlap_segment_ids": [
                segment["id"]
                for segment in context_segments
            ],

            "segment_ids": [
                segment["id"]
                for segment in all_segments
            ],

            "segment_count": len(all_segments),
            "core_word_count": core_word_count,
            "word_count": total_word_count,

            "split_reason_before": group[
                "split_reason_before"
            ],

            "contains_oversized_segment": any(
                segment["word_count"] > MAX_WORDS
                for segment in core_segments
            )
        }

        chunks.append(chunk)

    return chunks


def create_chunks(
    video_metadata: dict[str, Any],
    overwrite: bool = False
) -> dict[str, Any]:
    """
    Создаёт чанки на основе предварительно
    обработанной транскрибации.

    Результат:
    - chunks.json
    - chunks.txt
    """

    video_id = str(
        video_metadata.get("video_id") or ""
    ).strip()

    if not video_id:
        raise ValueError(
            "В метаданных отсутствует ID видео."
        )

    cleaned_data = load_cleaned_transcript(video_id)

    segments = cleaned_data.get("segments")

    if not isinstance(segments, list) or not segments:
        raise ValueError(
            "Нет сегментов для создания чанков."
        )

    if MAX_WORDS <= 0 or MAX_DURATION_SECONDS <= 0:
        raise ValueError(
            "Размер чанка и продолжительность должны быть положительными."
        )

    if OVERLAP_SEGMENTS < 0:
        raise ValueError(
            "Перекрытие не может быть отрицательным."
        )

    output_dir = CHUNKS_DIR / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "chunks.json"
    text_path = output_dir / "chunks.txt"

    if json_path.exists() and not overwrite:

        print("\nЧанки для этого видео уже существуют.")

        return json.loads(
            json_path.read_text(encoding="utf-8")
        )

    print("\nНачинаем разделение текста на чанки...")

    groups = split_into_groups(
        segments=segments,
        max_words=MAX_WORDS,
        max_duration_seconds=MAX_DURATION_SECONDS,
        pause_threshold_seconds=PAUSE_THRESHOLD_SECONDS,
        min_words_before_pause=MIN_WORDS_BEFORE_PAUSE
    )

    chunks = build_chunks(
        groups=groups,
        video_id=video_id,
        overlap_segments=OVERLAP_SEGMENTS
    )

    if not chunks:
        raise RuntimeError(
            "Не удалось создать чанки."
        )

    total_words = sum(
        chunk["core_word_count"]
        for chunk in chunks
    )

    statistics = {
        "source_segments_count": len(segments),
        "chunks_count": len(chunks),
        "total_words": total_words,
        "average_words_per_chunk": round(
            total_words / len(chunks), 2
        ),
        "average_duration_seconds": round(
            sum(
                group["segments"][-1]["end"]
                - group["segments"][0]["start"]
                for group in groups
            ) / len(groups),
            2
        )
    }

    result = {
        "video_id": video_id,

        "source_file": (
            f"data/transcripts/{video_id}/"
            "cleaned_transcript.json"
        ),

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),

        "settings": {
            "max_words": MAX_WORDS,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "pause_threshold_seconds": PAUSE_THRESHOLD_SECONDS,
            "min_words_before_pause": MIN_WORDS_BEFORE_PAUSE,
            "overlap_segments": OVERLAP_SEGMENTS
        },

        "statistics": statistics,
        "chunks": chunks
    }

    json_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    text_lines = []

    for chunk in chunks:

        start_time = format_timestamp(chunk["start"])
        end_time = format_timestamp(chunk["end"])

        header = (
            f"===== {chunk['chunk_id']} =====\n"
            f"Время: {start_time} - {end_time}\n"
            f"Слов: {chunk['word_count']}\n"
            f"Сегментов: {chunk['segment_count']}\n"
        )

        text_lines.append(
            header + "\n" + chunk["text"] + "\n"
        )

    text_path.write_text(
        "\n".join(text_lines),
        encoding="utf-8"
    )

    update_video_metadata(
        video_id,
        {
            "chunks_json": str(
                json_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "chunks_text": str(
                text_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "chunks_count": len(chunks),
            "chunk_statistics": statistics
        }
    )

    print("\nРазделение на чанки завершено!")
    print(f"Количество исходных сегментов: {len(segments)}")
    print(f"Количество чанков: {len(chunks)}")
    print(f"Всего слов: {total_words}")
    print(
        f"Среднее количество слов: "
        f"{statistics['average_words_per_chunk']}"
    )
    print(f"JSON: {json_path}")
    print(f"TXT: {text_path}")

    return result
