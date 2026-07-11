from echoes_of_perception.config import ArtDirectionConfig, Persona
from echoes_of_perception.prompts import build_vision_prompt, compose_image_prompt


def test_vision_prompt_excludes_art_direction() -> None:
    persona = Persona(id="poet", name="Poet", description="Transforms reality.")
    prompt = build_vision_prompt(persona, "A prior memory", 3)
    assert "crimson" not in prompt
    assert "Art Direction" not in prompt
    assert "primary anchor" in prompt
    assert "remembered truth" in prompt


def test_image_prompt_appends_only_configured_direction() -> None:
    bundle = compose_image_prompt(
        "A solitary figure in a field.",
        ArtDirectionConfig(enabled=True, palette=["crimson", "ivory"], atmosphere="melancholic"),
    )
    assert "Art Direction" in bundle.final_prompt
    assert "crimson, ivory" in bundle.final_prompt
    assert "melancholic" in bundle.final_prompt
