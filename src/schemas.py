from typing import Literal

from pydantic import BaseModel, Field, ConfigDict

EntityType = Literal[
    "programming_language",
    "library",
    "framework",
    "software_tool",
    "platform",
    "concept",
    "data_structure",
    "operation",
    "function_or_method",
    "algorithm",
    "protocol",
    "file_format",
    "other"
]


class AtomicEntity(BaseModel):
    """
    Одно атомарное понятие, найденное в тексте.
    """

    model_config = ConfigDict(extra="forbid")

    canonical_name: str = Field(
        description="Каноническое название понятия."
    )

    entity_type: EntityType = Field(
        description="Тип найденного понятия."
    )

    description: str = Field(
        description="Краткое описание понятия в контексте видео."
    )

    aliases: list[str] = Field(
        description="Другие варианты написания, реально встречающиеся в тексте."
    )

    evidence: str = Field(
        description="Точная цитата из исходного текста, подтверждающая наличие понятия."
    )


class EntityRelation(BaseModel):
    """
    Связь между двумя атомарными понятиями.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(
        description="Каноническое название исходного понятия."
    )

    relation: str = Field(
        description="Тип связи между понятиями."
    )

    target: str = Field(
        description="Каноническое название целевого понятия."
    )

    evidence: str = Field(
        description="Точная цитата, подтверждающая связь."
    )


class ChunkAnalysis(BaseModel):
    """
    Полный результат анализа одного текстового чанка.
    """

    model_config = ConfigDict(extra="forbid")

    main_topic: str = Field(
        description="Основная тема текстового фрагмента."
    )

    summary: str = Field(
        description="Краткое содержание фрагмента."
    )

    keywords: list[str] = Field(
        description="Ключевые слова и словосочетания."
    )

    entities: list[AtomicEntity] = Field(
        description="Список извлечённых атомарных понятий."
    )

    relations: list[EntityRelation] = Field(
        description="Связи между найденными понятиями."
    )
