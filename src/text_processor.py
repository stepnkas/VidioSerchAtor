from pathlib import Path
from datetime import datetime, timezone
from typing import Any
import unicodedata
import json
import re
import math


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"

VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def normalize_text(text: str) -> str:
    """
    Выполняет безопасную нормализацию текста.

    Не удаляет слова, знаки препинания и технические термины.
    """

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = "".join(
        char
        for char in text
        if not unicodedata.category(char).startswith("C")
        or char in "\t\n\r"
    )

    # NBSP и другие разновидности пробелов
    # будут объединены в обычные пробелы
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def update_video_metadata(
    video_id: str,
    preprocessing_info: dict[str, Any]
) -> None:
    """
    Обновляет metadata.json информацией
    о предварительной обработке текста.
    """

    metadata_path = VIDEOS_DIR / video_id / "metadata.json"

    if not metadata_path.exists():
        return

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    metadata.setdefault("preprocessing", {})
    metadata["preprocessing"].update(preprocessing_info)

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


def preprocess_transcript(
    video_metadata: dict[str, Any],
    overwrite: bool = False
) -> dict[str, Any]:
    """
    Выполняет предварительную обработку транскрибации.

    Создаёт:
    - cleaned_transcript.json
    - cleaned_transcript.txt

    Исходный transcript.json не изменяется.
    """

    video_id = str(
        video_metadata.get("video_id") or ""
    ).strip()

    if not video_id:
        raise ValueError(
            "В метаданных отсутствует ID видео."
        )

    transcription_info = video_metadata.get(
        "transcription", {}
    )

    source_relative_path = transcription_info.get(
        "json_file"
    )

    if source_relative_path:
        source_path = (
            PROJECT_ROOT / source_relative_path
        ).resolve()
    else:
        source_path = (
            TRANSCRIPTS_DIR
            / video_id
            / "transcript.json"
        )

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Исходная транскрибация не найдена: {source_path}"
        )

    output_dir = TRANSCRIPTS_DIR / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "cleaned_transcript.json"
    text_path = output_dir / "cleaned_transcript.txt"

    if json_path.exists() and not overwrite:
        print("\nПредварительная обработка уже выполнена.")

        return json.loads(
            json_path.read_text(encoding="utf-8")
        )

    original_data = json.loads(
        source_path.read_text(encoding="utf-8")
    )

    original_segments = original_data.get("segments")

    if not isinstance(original_segments, list):
        raise ValueError(
            "В transcript.json отсутствует список segments."
        )

    cleaned_segments = []

    removed_empty_count = 0
    changed_text_count = 0

    previous_start = -1.0

    for index, segment in enumerate(
        original_segments,
        start=1
    ):

        if not isinstance(segment, dict):
            raise ValueError(
                f"Некорректный сегмент №{index}."
            )

        try:
            start = float(segment["start"])
            end = float(segment["end"])

        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"Некорректные временные отметки "
                f"в сегменте №{index}."
            )

        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError(
                f"Некорректное время в сегменте №{index}."
            )

        if start < 0 or end < start:
            raise ValueError(
                f"Неправильный временной интервал "
                f"в сегменте №{index}."
            )

        if start < previous_start:
            raise ValueError(
                "Сегменты расположены не по порядку времени."
            )

        previous_start = start

        original_text = segment.get("text", "")

        cleaned_text = normalize_text(original_text)

        if not cleaned_text:
            removed_empty_count += 1
            continue

        if cleaned_text != original_text:
            changed_text_count += 1

        cleaned_segment = {
            "id": len(cleaned_segments) + 1,
            "source_segment_id": segment.get("id", index),
            "start": round(start, 3),
            "end": round(end, 3),
            "text": cleaned_text,
            "word_count": len(cleaned_text.split()),
            "char_count": len(cleaned_text)
        }

        cleaned_segments.append(cleaned_segment)

    if not cleaned_segments:
        raise RuntimeError(
            "После обработки не осталось текстовых сегментов."
        )

    total_words = sum(
        segment["word_count"]
        for segment in cleaned_segments
    )

    statistics = {
        "original_segments_count": len(original_segments),
        "cleaned_segments_count": len(cleaned_segments),
        "removed_empty_segments_count": removed_empty_count,
        "changed_text_segments_count": changed_text_count,
        "total_words": total_words,
        "total_characters": sum(
            segment["char_count"]
            for segment in cleaned_segments
        ),
        "average_words_per_segment": round(
            total_words / len(cleaned_segments),
            2
        )
    }

    result = {
        "video_id": video_id,
        "language": original_data.get("language"),
        "source_file": str(
            source_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/"),

        "processed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),

        "processing_settings": {
            "unicode_normalization": "NFKC",
            "whitespace_normalization": True,
            "removed_empty_segments": True,
            "removed_duplicate_segments": False,
            "removed_filler_words": False
        },

        "statistics": statistics,
        "segments": cleaned_segments
    }

    json_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    transcript_lines = []

    for segment in cleaned_segments:

        line = (
            f"[{segment['start']:.2f} - "
            f"{segment['end']:.2f}] "
            f"{segment['text']}"
        )

        transcript_lines.append(line)

    text_path.write_text(
        "\n".join(transcript_lines),
        encoding="utf-8"
    )

    update_video_metadata(
        video_id,
        {
            "cleaned_transcript_json": str(
                json_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "cleaned_transcript_text": str(
                text_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "statistics": statistics,
            "processed_at_utc": result["processed_at_utc"]
        }
    )

    print("\nПредварительная обработка завершена!")
    print(f"Исходных сегментов: {len(original_segments)}")
    print(f"Обработанных сегментов: {len(cleaned_segments)}")
    print(f"Удалено пустых сегментов: {removed_empty_count}")
    print(f"Всего слов: {total_words}")
    print(f"JSON: {json_path}")
    print(f"TXT: {text_path}")

    return result
