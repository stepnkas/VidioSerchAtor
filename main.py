from pathlib import Path
import json

from yt_dlp.utils import DownloadError

from src.downloader import download_video
from src.audio_extractor import extract_audio
from src.transcriber import transcribe_audio
from src.text_processor import preprocess_transcript
from src.chunker import create_chunks
from src.chunk_analyzer import analyze_video_chunks


PROJECT_ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def select_existing_video() -> dict | None:
    """
    Показывает список ранее загруженных видео
    и позволяет выбрать одно из них.
    """

    metadata_files = sorted(
        VIDEOS_DIR.glob("*/metadata.json")
    )

    videos = []

    for metadata_path in metadata_files:

        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

            videos.append(metadata)

        except (OSError, json.JSONDecodeError) as error:

            print(
                f"Не удалось прочитать {metadata_path}: {error}"
            )

    if not videos:
        print("\nЗагруженные видео не найдены.")
        return None

    print("\nСписок загруженных видео:")

    for index, metadata in enumerate(videos, start=1):

        print(
            f"{index}. {metadata.get('title', 'Без названия')} "
            f"(ID: {metadata.get('video_id')})"
        )

    choice = input("\nВыберите номер видео: ").strip()

    if not choice.isdigit():
        print("Необходимо ввести номер из списка.")
        return None

    index = int(choice) - 1

    if index < 0 or index >= len(videos):
        print("Видео с таким номером не найдено.")
        return None

    return videos[index]


def ensure_audio(metadata: dict) -> dict:
    """
    Проверяет наличие аудио.
    Если аудио отсутствует, извлекает его.
    """

    audio_info = metadata.get("audio")

    if isinstance(audio_info, dict):

        relative_path = audio_info.get("file_path")

        if relative_path:

            audio_path = (
                PROJECT_ROOT / relative_path
            ).resolve()

            if audio_path.is_file():
                return audio_info

    audio_info = extract_audio(metadata)

    metadata["audio"] = audio_info

    return audio_info


def main() -> None:

    print("=" * 55)
    print("              VIDIO SERCH ATOR")
    print("=" * 55)

    print("\nЧто хотите сделать?")
    print("1. Скачать новое видео")
    print("2. Обработать уже загруженное видео")

    choice = input("\nВаш выбор: ").strip()

    try:

        # Этап 1. Получение видео
        if choice == "1":

            url = input(
                "\nВведите ссылку на видео: "
            ).strip()

            if not url:
                print("Ссылка не указана.")
                return

            metadata = download_video(url)

        elif choice == "2":

            metadata = select_existing_video()

            if metadata is None:
                return

        else:

            print("Неизвестная команда.")
            return

        # Этап 2. Проверка аудио
        print("\n[1/6] Проверка аудиофайла...")

        ensure_audio(metadata)

        # Этап 3. Транскрибация
        print("\n[2/6] Транскрибация Whisper...")

        transcription = transcribe_audio(metadata)

        # Этап 4. Предварительная обработка
        print("\n[3/6] Предварительная обработка текста...")

        cleaned_transcript = preprocess_transcript(metadata)

        # Этап 5. Разделение на чанки
        print("\n[4/6] Разделение текста на чанки...")

        chunks_data = create_chunks(metadata)

        # Этап 6. Анализ чанков локальной LLM
        print("\n[5/6] Анализ чанков с помощью Ollama...")

        analysis_results = analyze_video_chunks(
            video_metadata=metadata,
            max_chunks=None,
            overwrite=False
        )

        print("\n" + "=" * 55)
        print("                 РЕЗУЛЬТАТ")
        print("=" * 55)

        print(f"Видео: {metadata['title']}")
        print(f"ID: {metadata['video_id']}")
        print(f"Язык: {transcription['language']}")

        print(
            f"Исходных сегментов: "
            f"{transcription['segments_count']}"
        )

        print(
            f"Обработанных сегментов: "
            f"{cleaned_transcript['statistics']['cleaned_segments_count']}"
        )

        print(
            f"Всего слов: "
            f"{cleaned_transcript['statistics']['total_words']}"
        )

        print(
            f"Создано чанков: "
            f"{chunks_data['statistics']['chunks_count']}"
        )

        print(
            f"Обработано LLM за запуск: "
            f"{analysis_results['statistics']['processed_this_run']}"
        )

        print(
            f"Всего обработано чанков: "
            f"{analysis_results['statistics']['completed_chunks']}"
        )

        print(
            f"Осталось обработать: "
            f"{analysis_results['statistics']['remaining_chunks']}"
        )

        print(
            f"Извлечено понятий: "
            f"{analysis_results['statistics']['total_entities']}"
        )

        print(
            f"Найдено связей: "
            f"{analysis_results['statistics']['total_relations']}"
        )

        print("\nФайлы результатов:")

        print(
            f"Транскрибация: "
            f"data/transcripts/{metadata['video_id']}/transcript.json"
        )

        print(
            f"Очищенный текст: "
            f"data/transcripts/{metadata['video_id']}/cleaned_transcript.txt"
        )

        print(
            f"Чанки: "
            f"data/chunks/{metadata['video_id']}/chunks.json"
        )

        print(
            f"База знаний: "
            f"data/knowledge/{metadata['video_id']}/analysis.json"
        )

        print("\nОбработка завершена!")

    except (
        ValueError,
        RuntimeError,
        FileNotFoundError,
        FileExistsError,
        DownloadError,
        OSError,
        json.JSONDecodeError
    ) as error:

        print(f"\nОшибка обработки: {error}")

    except Exception as error:

        print(f"\nНепредвиденная ошибка: {error}")
        raise


if __name__ == "__main__":
    main()
