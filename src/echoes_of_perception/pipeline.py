from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import ExperimentArtifacts, file_hash, now_iso, slugify_text
from .clients import OpenAIChatJSONClient, OpenAIImageClient
from .config import AppConfig, PersonaCatalog, SequenceConfig, resolve_env
from .prompts import build_curator_prompt, build_vision_prompt, compose_image_prompt


@dataclass
class VisionResult:
    persona_id: str
    persona_name: str
    iteration: int
    analysis: dict[str, Any]
    memory: str
    generation_prompt: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VisionResult":
        raw_analysis = value.get("analysis") or {}
        if isinstance(raw_analysis, dict):
            analysis = raw_analysis
        elif isinstance(raw_analysis, list):
            analysis = {"items": raw_analysis}
        else:
            analysis = {"summary": str(raw_analysis)}
        return cls(
            persona_id=str(value["persona_id"]),
            persona_name=str(value["persona_name"]),
            iteration=int(value["iteration"]),
            analysis=analysis,
            memory=str(value["memory"]),
            generation_prompt=str(value["generation_prompt"]),
        )


@dataclass
class CuratorResult:
    titles: list[dict[str, str]]
    selected_title: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CuratorResult":
        titles = [dict(item) for item in value.get("titles") or []]
        return cls(titles=titles, selected_title=str(value["selected_title"]))


class ExperimentRunner:
    def __init__(
        self,
        config: AppConfig,
        personas: PersonaCatalog,
        sequence: SequenceConfig,
    ) -> None:
        self.config = config
        self.personas = personas
        self.sequence = sequence
        self._validate_sequence()

    def _validate_sequence(self) -> None:
        missing = [
            persona_id
            for persona_id in self.sequence.personas
            if persona_id not in self.personas.personas
        ]
        if missing:
            raise KeyError(f"Sequence references missing personas: {', '.join(missing)}")

    def _vision_client(self) -> OpenAIChatJSONClient:
        model_cfg = self.config.models["vision"]
        api_key = resolve_env(model_cfg.api_key_env, os.environ.get("OPENAI_API_KEY"))
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the vision model")
        return OpenAIChatJSONClient(
            base_url=model_cfg.base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model_cfg.model,
            timeout=model_cfg.timeout,
            temperature=model_cfg.temperature,
        )

    def _curator_client(self) -> OpenAIChatJSONClient:
        model_cfg = self.config.models["curator"]
        api_key = resolve_env(model_cfg.api_key_env, os.environ.get("OPENAI_API_KEY"))
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the curator model")
        return OpenAIChatJSONClient(
            base_url=model_cfg.base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model_cfg.model,
            timeout=model_cfg.timeout,
            temperature=model_cfg.temperature,
        )

    def _image_client(self) -> OpenAIImageClient:
        model_cfg = self.config.models["image"]
        api_key = resolve_env(model_cfg.api_key_env, os.environ.get("OPENAI_API_KEY"))
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the image model")
        return OpenAIImageClient(
            base_url=model_cfg.base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model_cfg.model,
            quality=model_cfg.quality,
            timeout=model_cfg.timeout,
        )

    def run(self, input_image: Path, experiment_name: str | None = None) -> ExperimentArtifacts:
        output_root = self.config.run.output_root
        output_root.mkdir(parents=True, exist_ok=True)
        index = len([path for path in output_root.iterdir() if path.is_dir()]) + 1
        experiment_folder = output_root / f"experiment_{index:03d}"
        artifacts = ExperimentArtifacts(root=experiment_folder, original_image=input_image)
        artifacts.prepare()
        original_copy = artifacts.original_copy()

        vision_client = self._vision_client()
        image_client = self._image_client()
        curator_client = self._curator_client()
        previous_memory = ""
        current_image_bytes = original_copy.read_bytes()
        current_mime = "image/png"
        memory_chain: list[str] = []
        try:
            for iteration, persona_id in enumerate(self.sequence.personas, start=1):
                persona = self.personas.personas[persona_id]
                vision_prompt = build_vision_prompt(persona, previous_memory, iteration)
                vision_data = vision_client.generate_from_image(
                    vision_prompt, current_image_bytes, current_mime
                )
                vision_result = VisionResult.from_dict(vision_data)
                memory_chain.append(vision_result.memory)
                prompt_bundle = compose_image_prompt(
                    vision_result.generation_prompt, self.config.art_direction
                )
                image_bytes = image_client.generate(
                    prompt_bundle.final_prompt,
                    aspect_ratio=self.config.art_direction.aspect_ratio,
                )
                artifacts.write_iteration(
                    iteration=iteration,
                    persona_id=persona.id,
                    persona_name=persona.name,
                    analysis=vision_result.analysis,
                    memory=vision_result.memory,
                    semantic_prompt=prompt_bundle.semantic_prompt,
                    final_prompt=prompt_bundle.final_prompt,
                    vision_response=vision_data,
                    image_bytes=image_bytes,
                )
                current_image_bytes = image_bytes
                current_mime = "image/png"
                previous_memory = vision_result.memory

            first_memory = memory_chain[0] if memory_chain else ""
            last_memory = memory_chain[-1] if memory_chain else ""
            curator_data = curator_client.generate_from_text(
                build_curator_prompt(first_memory, last_memory, memory_chain)
            )
            curator_result = CuratorResult.from_dict(curator_data)

            manifest = {
                "title": curator_result.selected_title,
                "created_at": now_iso(),
                "sequence": self.sequence.name,
                "iterations": len(self.sequence.personas),
                "vision_model": self.config.models["vision"].model,
                "image_model": self.config.models["image"].model,
                "curator_model": self.config.models["curator"].model,
                "art_direction": self.config.art_direction.model_dump(),
                "input_image": str(original_copy.relative_to(artifacts.root)),
                "input_image_sha256": file_hash(original_copy),
                "final_image": f"final/{slugify_text(curator_result.selected_title)}.png",
                "memory_chain": memory_chain,
                "experiment_name": experiment_name,
            }
            artifacts.write_final(
                final_image=current_image_bytes,
                title=curator_result.selected_title,
                manifest=manifest,
                title_candidates=curator_result.titles,
            )
            artifacts.build_gallery()
            artifacts.build_contact_sheet()
            return artifacts
        finally:
            vision_client.close()
            image_client.close()
            curator_client.close()
