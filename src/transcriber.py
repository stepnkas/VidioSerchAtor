from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import json

from faster_whisper import WhisperModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"

MODELS_DIR = PROJECT_ROOT / "models" / "faster-whisper"

MODEL_SIZE = "small"

DEVICE = "cpu"

COMPUTE_TYPE = "int8"


def transcribe_audio(
    video_metadata: dict[str, Any],
    language: str | None = None,
    overwrite: bool = False
) -> dict[str, Any]:
    """
    Выполняет транскрибацию аудиофайла с помощью faster-whisper.

    Результаты сохраняются в JSON и TXT.

    Args:
        video_metadata: Метаданные видео с информацией об аудио.
        language: Язык речи (например, ru, en).
                  None означает автоматическое определение.
        overwrite: Разрешить повторную транскрибацию.

    Returns:
        Словарь с результатами распознавания.
    """

    video_id = str(
        video_metadata.get("video_id") or ""
    ).strip()

    if not video_id:
        raise ValueError("В метаданных отсутствует ID видео.")

    audio_info = video_metadata.get("audio")

    if not isinstance(audio_info, dict):
        raise ValueError(
            "В метаданных отсутствует информация об аудио. "
            "Сначала необходимо выполнить extract_audio()."
        )

    relative_audio_path = audio_info.get("file_path")

    if not relative_audio_path:
        raise ValueError("В метаданных отсутствует путь к аудио.")

    audio_path = (
        PROJECT_ROOT / relative_audio_path
    ).resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Аудиофайл не найден: {audio_path}"
        )

    output_dir = TRANSCRIPTS_DIR / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "transcript.json"
    text_path = output_dir / "transcript.txt"

    if json_path.exists() and text_path.exists() and not overwrite:
        print("\nТранскрибация этого видео уже существует.")
        print(f"Результат: {json_path}")

        return json.loads(
            json_path.read_text(encoding="utf-8")
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nЗагружаем модель Whisper...")
    print(f"Модель: {MODEL_SIZE}")
    print(f"Устройство: {DEVICE}")
    print(f"Тип вычислений: {COMPUTE_TYPE}")

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=str(MODELS_DIR)
    )

    print("\nНачинаем распознавание речи...")
    print(f"Аудиофайл: {audio_path}")

    segments_generator, info = model.transcribe(
        str(audio_path),

        # None = автоматическое определение языка
        language=language,

        # Точность поиска при распознавании
        beam_size=5,

        # Обнаружение участков с речью
        vad_filter=True,

        # Не нужны отметки каждого отдельного слова
        word_timestamps=False,

        # Учитывать предыдущий контекст
        condition_on_previous_text=True,

        # Показывать ход обработки
        log_progress=True
    )

    # transcribe() возвращает генератор.
    segments_data = []

    for segment in segments_generator:

        segment_text = segment.text.strip()

        if not segment_text:
            continue

        segments_data.append({
            "id": len(segments_data) + 1,
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": segment_text
        })

    if not segments_data:
        raise RuntimeError(
            "Whisper не обнаружил речь в аудиофайле."
        )

    # Полная информация о транскрибации
    result = {
        "video_id": video_id,
        "audio_file": str(
            audio_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/"),

        "model": MODEL_SIZE,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,

        "language": info.language,
        "language_probability": round(
            float(info.language_probability), 4
        ),

        "duration_seconds": round(
            float(info.duration), 3
        ),

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),

        "segments_count": len(segments_data),
        "segments": segments_data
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

    for segment in segments_data:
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

    metadata_path = (
        PROJECT_ROOT
        / "data"
        / "videos"
        / video_id
        / "metadata.json"
    )

    if metadata_path.exists():
        saved_metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        saved_metadata["transcription"] = {
            "json_file": str(
                json_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "text_file": str(
                text_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),

            "language": info.language,
            "model": MODEL_SIZE
        }

        metadata_path.write_text(
            json.dumps(
                saved_metadata,
                ensure_ascii=False,
                indent=4
            ),
            encoding="utf-8"
        )

    print("\nТранскрибация завершена!")
    print(f"Определённый язык: {info.language}")
    print(
        f"Вероятность определения языка: "
        f"{info.language_probability:.2%}"
    )
    print(f"Количество фрагментов: {len(segments_data)}")
    print(f"JSON: {json_path}")
    print(f"TXT: {text_path}")

    return result
