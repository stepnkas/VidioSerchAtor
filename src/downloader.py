
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
import json

from yt_dlp import YoutubeDL


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def download_video(url: str) -> dict[str, Any]:
    """
    Загружает одно видео по ссылке и сохраняет его метаданные.

    Args:
        url: Ссылка на видео.

    Returns:
        Словарь с информацией о загруженном видео.
    """

    url = url.strip()

    if not url:
        raise ValueError("Ссылка на видео не может быть пустой.")

    if not url.startswith(("https://", "http://")):
        raise ValueError("Необходимо указать корректную HTTP/HTTPS ссылку.")

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    # Настройки yt-dlp
    ydl_opts = {
        # Выбираем лучший формат, в котором уже есть и видео, и аудио.
        # Пока не используем FFmpeg для объединения отдельных потоков.
        "format": "best[ext=mp4]/best",

        # Каждое видео будет сохраняться в своей папке по ID.
        "outtmpl": str(
            VIDEOS_DIR / "%(id)s" / "video.%(ext)s"
        ),

        "noplaylist": True,

        "windowsfilenames": True,

        "overwrites": False,

        "quiet": False,
        "no_warnings": False,
    }

    print("\nЗагрузка видио...\n")

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

        if not info:
            raise RuntimeError("Не удалось получить информацию о видео.")

        # Приводим информацию к JSON-совместимому виду.
        info = ydl.sanitize_info(info)

    video_id = str(info.get("id") or "")
    title = info.get("title") or "Без названия"
    extension = info.get("ext") or "unknown"

    if not video_id:
        raise RuntimeError("Не удалось получить ID видео.")

    video_dir = VIDEOS_DIR / video_id
    video_path = video_dir / f"video.{extension}"

    if not video_path.exists():
        raise FileNotFoundError(
            f"Видео не найдено по ожидаемому пути: {video_path}"
        )

    metadata = {
        "video_id": video_id,
        "title": title,
        "url": info.get("webpage_url") or url,
        "uploader": info.get("uploader") or info.get("channel"),
        "duration_seconds": info.get("duration"),
        "upload_date": info.get("upload_date"),
        "width": info.get("width"),
        "height": info.get("height"),
        "extension": extension,
        "file_path": video_path.relative_to(PROJECT_ROOT).as_posix(),
        "downloaded_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
    }

    metadata_path = video_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nВидео загружено")
    print(f"Название: {title}")
    print(f"ID: {video_id}")
    print(f"Файл: {video_path}")
    print(f"Метаданные: {metadata_path}")

    return metadata
