
from typing import TypeVar

from pydantic import BaseModel
from ollama import chat

MODEL_NAME = "qwen3.5:4b"

# Настройки генерации
TEMPERATURE = 0

# Размер контекстного окна
CONTEXT_SIZE = 8192

# Максимальное количество генерируемых токенов
MAX_OUTPUT_TOKENS = 4096

T = TypeVar("T", bound=BaseModel)

def generate_structured_response(
    prompt: str,
    response_model: type[T]
) -> T:
    """
    Отправляет запрос локальной модели через Ollama.

    Получает структурированный JSON
    и проверяет его через Pydantic.
    """

    if not prompt.strip():
        raise ValueError(
            "Текст запроса не может быть пустым."
        )

    print(f"\nИспользуем локальную модель: {MODEL_NAME}")

    try:
        response = chat(
            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            format=response_model.model_json_schema(),

            think=False,

            options={
                "temperature": TEMPERATURE,
                "num_ctx": CONTEXT_SIZE,
                "num_predict": MAX_OUTPUT_TOKENS
            },

            stream=False
        )

    except Exception as error:
        raise RuntimeError(
            "Не удалось получить ответ от Ollama. "
            "Проверьте работу локального сервера. "
            f"Подробности: {error}"
        ) from error

    content = (
        response.message.content or ""
    ).strip()

    thinking = (
        response.message.thinking or ""
    ).strip()

    if not content:

        print("\nОТЛАДОЧНАЯ ИНФОРМАЦИЯ")
        print("-" * 40)

        print(
            f"Длина content: {len(content)}"
        )

        print(
            f"Длина thinking: {len(thinking)}"
        )

        print(
            f"Причина завершения: "
            f"{getattr(response, 'done_reason', None)}"
        )

        print(
            f"Количество обработанных токенов: "
            f"{getattr(response, 'eval_count', None)}"
        )

        print("-" * 40)

        if thinking:
            raise RuntimeError(
                "Ollama вернула текст только в поле thinking, "
                "но не вернула итоговый ответ в content. "
                "Проверьте настройки think и версию Ollama."
            )

        raise RuntimeError(
            "Ollama не вернула ни итоговый ответ, "
            "ни текст рассуждения."
        )

    try:

        validated_response = response_model.model_validate_json(
            content
        )

    except Exception as error:

        print("\nПолучен ответ, но он не соответствует JSON Schema.")
        print("Первые 1000 символов ответа:")
        print(content[:1000])

        raise RuntimeError(
            "Ответ Ollama не соответствует "
            "ожидаемой структуре JSON."
        ) from error

    return validated_response


def get_model_name() -> str:
    """
    Возвращает название используемой модели.
    """

    return MODEL_NAME
