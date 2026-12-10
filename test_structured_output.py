from ollama import chat

from src.schemas import ChunkAnalysis


def main():

    prompt = """
    Проанализируй текст.

    Сегодня мы изучаем Python.
    Для работы с таблицами используется Pandas.
    Pandas позволяет создавать DataFrame.

    Извлеки понятия, их описания и связи.
    Не придумывай информацию.
    """

    response = chat(
        model="qwen3.5:4b",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        format=ChunkAnalysis.model_json_schema(),

        think=False,

        options={
            "temperature": 0,
            "num_ctx": 8192
        },

        stream=False
    )

    # Проверяем ответ через Pydantic
    result = ChunkAnalysis.model_validate_json(
        response.message.content
    )

    print("\nРЕЗУЛЬТАТ АНАЛИЗА:\n")

    print(
        result.model_dump_json(indent=4)
    )


if __name__ == "__main__":
    main()
