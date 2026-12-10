from ollama import chat


def main():
    print("Проверяем подключение к Ollama...")

    response = chat(
        model="qwen3.5:4b",

        messages=[
            {
                "role": "user",
                "content": (
                    "Объясни на русском языке, "
                    "что такое Pandas в Python."
                )
            }
        ],

        options={
            "temperature": 0
        },

        stream=False
    )

    print("\nОтвет модели:\n")
    print(response.message.content)


if __name__ == "__main__":
    main()
