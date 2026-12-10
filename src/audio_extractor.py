from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import json
import shutil
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = PROJECT_ROOT / "data" / "audio"

def extract_audio(
    video_metadata: dict[str, Any],
    overwrite: bool = False
) -> dict[str, Any]:
    """
    Извлекает аудиодорожку из загруженного видео.

    Результат сохраняется в формате WAV:
    - Частота дискретизации: 16000 Hz
    - Каналы: 1 (моно)
    - Кодек: PCM 16-bit

    Args:
        video_metadata: Метаданные видео из downloader.py.
        overwrite: Разрешить перезапись существующего аудио.

    Returns:
        Словарь с информацией об извлечённом аудио.
    """

    video_id = str(video_metadata.get("video_id") or "").strip()
    relative_video_path = video_metadata.get("file_path")

    if not video_id:
        raise ValueError("В метаданных отсутствует ID видео.")

    if not relative_video_path:
        raise ValueError("В метаданных отсутствует путь к видео.")

    video_path = (PROJECT_ROOT / relative_video_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Видеофайл не найден: {video_path}"
        )

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise RuntimeError(
            "FFmpeg не найден. Проверьте его установку и PATH."
        )

    output_dir = AUDIO_DIR / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = output_dir / "audio.wav"

    if audio_path.exists() and not overwrite:
        raise FileExistsError(
            f"Аудиофайл уже существует: {audio_path}. "
            "Для повторного извлечения используйте overwrite=True."
        )

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y" if overwrite else "-n",

        "-i", str(video_path),

        "-map", "0:a:0",

        "-vn",

        "-ac", "1",

        "-ar", "16000",

        "-c:a", "pcm_s16le",

        str(audio_path)
    ]

    print("\nНачинаем извлечение аудио...")
    print(f"Исходное видео: {video_path}")

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

    except subprocess.CalledProcessError as error:
        # Удаляем неполный файл, если FFmpeg завершился с ошибкой
        if audio_path.exists():
            audio_path.unlink()

        error_message = (error.stderr or "").strip()

        raise RuntimeError(
            "Не удалось извлечь аудио.\n"
            f"Сообщение FFmpeg: {error_message}"
        ) from error

    if not audio_path.is_file() or audio_path.stat().st_size <= 44:
        raise RuntimeError(
            "Аудиофайл не создан или получился некорректным."
        )

    audio_info = {
        "file_path": audio_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "format": "wav",
        "codec": "pcm_s16le",
        "sample_rate_hz": 16000,
        "channels": 1,
        "extracted_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")
    }

    metadata_path = video_path.parent / "metadata.json"

    if metadata_path.exists():
        saved_metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
    else:
        saved_metadata = dict(video_metadata)

    saved_metadata["audio"] = audio_info

    metadata_path.write_text(
        json.dumps(
            saved_metadata,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nАудио успешно извлечено!")
    print(f"Файл: {audio_path}")
    print(f"Формат: WAV")
    print(f"Частота: 16000 Hz")
    print(f"Каналы: Mono")

    return audio_info
