from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

try:
    import yaml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    yaml = None


class RunConfig(BaseModel):
    output_root: Path = Path("experiments")
    vision_retries: int = 2
    curator_retries: int = 2


class ModelConfig(BaseModel):
    provider: str
    model: str
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str | None = None
    temperature: float | None = None
    quality: Literal["low", "medium", "high", "auto"] = "auto"
    timeout: float = 180.0

    @model_validator(mode="after")
    def _validate_base_url(self) -> "ModelConfig":
        if self.provider == "openai" and not self.base_url:
            self.base_url = "https://api.openai.com/v1"
        return self


class ArtDirectionConfig(BaseModel):
    enabled: bool = True
    palette: list[str] = Field(default_factory=list)
    atmosphere: str | None = None
    lighting: str | None = None
    texture: str | None = None
    contrast: str | None = None
    saturation: str | None = None
    aspect_ratio: str | None = None


class AppConfig(BaseModel):
    run: RunConfig = Field(default_factory=RunConfig)
    models: dict[str, ModelConfig]
    art_direction: ArtDirectionConfig = Field(default_factory=ArtDirectionConfig)


class Persona(BaseModel):
    id: str
    name: str
    description: str


class PersonaCatalog(BaseModel):
    personas: dict[str, Persona]


class SequenceConfig(BaseModel):
    name: str
    personas: list[str]


def _load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    if yaml is not None:
        return yaml.safe_load(text)
    return json.loads(text)


def load_env_dir(path: Path) -> None:
    if not path.exists():
        return
    for env_file in sorted(path.glob("*.env")):
        if not env_file.is_file():
            continue
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            if value and value[0] == value[-1] and value.startswith(("'", '"')):
                value = value[1:-1]
            os.environ.setdefault(key, value.strip())


def load_config(path: Path) -> AppConfig:
    return AppConfig.model_validate(_load_yaml(path))


def load_personas(path: Path) -> PersonaCatalog:
    raw = _load_yaml(path) or {}
    personas = {}
    for persona_id, payload in (raw.get("personas") or {}).items():
        data = dict(payload or {})
        data_id = data.pop("id", persona_id)
        if data_id != persona_id:
            raise ValueError(f"Persona key {persona_id!r} does not match persona id {data_id!r}")
        personas[persona_id] = Persona(id=data_id, **data)
    return PersonaCatalog(personas=personas)


def load_sequence(path: Path) -> SequenceConfig:
    return SequenceConfig.model_validate(_load_yaml(path))


def resolve_env(value: str | None, default: str | None = None) -> str | None:
    if value:
        return os.environ.get(value, default)
    return default
