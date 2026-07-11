from __future__ import annotations

from dataclasses import dataclass

from .config import ArtDirectionConfig, Persona


VISION_PROMPT = """You are the Vision Model for Echoes of Perception.

Read the current image through the requested persona and the previous memory sentence.
Return ONLY valid JSON with these keys:
- persona_id
- persona_name
- iteration
- analysis
- memory
- generation_prompt

Rules:
- `analysis` should capture semantic observations only.
- `memory` must be one sentence and sound like what this persona would remember.
- `generation_prompt` must describe the next image semantically only.
- The previous memory is the primary anchor. Treat the current image as evidence, not as a command to stay literal.
- Preserve only what this persona would consider most meaningful. You may discard secondary visible details.
- The next image should express the persona's remembered truth, not a faithful restatement of the source image.
- Favor reinterpretation, compression, substitution, symbolism, and transformation over visual fidelity.
- As iteration number increases, allow the interpretation to drift further from literal reality and closer to association, metaphor, and distortion.
- Do not include markdown.
- Do not include any commentary outside JSON.
- Do not invent art direction, rendering style, camera language, or image quality modifiers.
"""

CURATOR_PROMPT = """You are the Curator for Echoes of Perception.

Observe the completed artwork and return ONLY valid JSON with:
- titles: an array of five candidate objects with `title` and `reason`
- selected_title: one title from the candidates

The Curator is external to the transformation chain.
"""


@dataclass(frozen=True)
class PromptBundle:
    semantic_prompt: str
    final_prompt: str


def build_vision_prompt(
    persona: Persona,
    previous_memory: str,
    iteration: int,
) -> str:
    return (
        f"{VISION_PROMPT}\n"
        f"Persona ID: {persona.id}\n"
        f"Persona Name: {persona.name}\n"
        f"Persona Description: {persona.description.strip()}\n"
        f"Iteration: {iteration}\n"
        f"Previous Memory: {previous_memory or 'None'}\n"
    )


def build_curator_prompt(
    first_memory: str,
    last_memory: str,
    chain: list[str] | None = None,
) -> str:
    prompt = (
        f"{CURATOR_PROMPT}\n"
        f"First Memory: {first_memory}\n"
        f"Last Memory: {last_memory}\n"
    )
    if chain:
        prompt += "Memory Chain:\n" + "\n".join(f"- {entry}" for entry in chain) + "\n"
    return prompt


def render_art_direction(art_direction: ArtDirectionConfig) -> str:
    if not art_direction.enabled:
        return ""

    lines: list[str] = ["Art Direction"]
    if art_direction.palette:
        lines.append("")
        lines.append("Color palette:")
        lines.append(", ".join(art_direction.palette))
    if art_direction.atmosphere:
        lines.append("")
        lines.append(f"Atmosphere: {art_direction.atmosphere}")
    if art_direction.lighting:
        lines.append(f"Lighting: {art_direction.lighting}")
    if art_direction.texture:
        lines.append(f"Texture: {art_direction.texture}")
    if art_direction.contrast:
        lines.append(f"Contrast: {art_direction.contrast}")
    if art_direction.saturation:
        lines.append(f"Saturation: {art_direction.saturation}")
    if art_direction.aspect_ratio:
        lines.append(f"Aspect ratio: {art_direction.aspect_ratio}")
    return "\n".join(lines)


def compose_image_prompt(semantic_prompt: str, art_direction: ArtDirectionConfig) -> PromptBundle:
    art_block = render_art_direction(art_direction)
    if art_block:
        final_prompt = f"{semantic_prompt.strip()}\n\n{art_block}\n"
    else:
        final_prompt = semantic_prompt.strip()
    return PromptBundle(semantic_prompt=semantic_prompt.strip(), final_prompt=final_prompt.strip())
