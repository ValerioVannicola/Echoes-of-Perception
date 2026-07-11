from pathlib import Path
from io import BytesIO

from PIL import Image

from echoes_of_perception.config import (
    AppConfig,
    ArtDirectionConfig,
    ModelConfig,
    Persona,
    PersonaCatalog,
    RunConfig,
    SequenceConfig,
)
from echoes_of_perception.artifacts import slugify_text
from echoes_of_perception.pipeline import ExperimentRunner


class FakeVisionClient:
    def __init__(self) -> None:
        self.prompts = []

    def generate_from_image(self, prompt: str, image_bytes: bytes, mime_type: str):
        self.prompts.append(prompt)
        return {
            "persona_id": "poet",
            "persona_name": "Poet",
            "iteration": 1,
            "analysis": {"subjects": ["woman"]},
            "memory": "Loneliness often wears bright colors.",
            "generation_prompt": "A solitary woman beneath a red umbrella.",
        }

    def close(self) -> None:
        pass


class FakeImageClient:
    def __init__(self) -> None:
        self.prompts = []

    def generate(self, prompt: str, aspect_ratio: str | None = None) -> bytes:
        self.prompts.append((prompt, aspect_ratio))
        return b"fake-image"

    def close(self) -> None:
        pass


class FakeCuratorClient:
    def __init__(self) -> None:
        self.prompts = []

    def generate_from_text(self, prompt: str):
        self.prompts.append(prompt)
        return {
            "titles": [{"title": "What Remained", "reason": "Keeps the chain in view."}],
            "selected_title": "What Remained",
        }

    def close(self) -> None:
        pass


def test_runner_writes_artifacts(monkeypatch, tmp_path: Path) -> None:
    input_image = tmp_path / "input.png"
    buffer = BytesIO()
    Image.new("RGB", (1, 1), "white").save(buffer, format="PNG")
    input_image.write_bytes(buffer.getvalue())
    config = AppConfig(
        run=RunConfig(output_root=tmp_path / "experiments"),
        models={
            "vision": ModelConfig(provider="openai", model="gpt-5.6-sol"),
            "image": ModelConfig(provider="openai", model="gpt-image-2"),
            "curator": ModelConfig(provider="openai", model="gpt-5.6-sol"),
        },
        art_direction=ArtDirectionConfig(enabled=True, palette=["crimson"]),
    )
    personas = PersonaCatalog(personas={"poet": Persona(id="poet", name="Poet", description="x")})
    sequence = SequenceConfig(name="default", personas=["poet"])
    runner = ExperimentRunner(config=config, personas=personas, sequence=sequence)
    monkeypatch.setattr(runner, "_vision_client", lambda: FakeVisionClient())
    monkeypatch.setattr(runner, "_image_client", lambda: FakeImageClient())
    monkeypatch.setattr(runner, "_curator_client", lambda: FakeCuratorClient())
    artifacts = runner.run(input_image=input_image, experiment_name="demo")
    assert artifacts.iterations[0].image_path.name == "01-poet.png"
    assert (artifacts.final_root / f"{slugify_text('What Remained')}.png").exists()
    assert (artifacts.final_root / "artwork_manifest.json").exists()
    assert (artifacts.final_root / "gallery.html").exists()
    assert (artifacts.final_root / "contact_sheet.png").exists()
