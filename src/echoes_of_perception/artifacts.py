from __future__ import annotations

import hashlib
import json
import shutil
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def slugify_int(value: int) -> str:
    return f"{value:02d}"


def slugify_text(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "untitled"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class IterationArtifact:
    root: Path
    iteration: int
    persona_id: str
    persona_name: str
    analysis: dict[str, Any]
    memory: str
    semantic_prompt: str
    final_prompt: str
    image_path: Path
    vision_response: dict[str, Any]


@dataclass
class ExperimentArtifacts:
    root: Path
    original_image: Path
    original_copy_path: Path | None = None
    iterations: list[IterationArtifact] = field(default_factory=list)
    title: str | None = None
    title_candidates: list[dict[str, str]] = field(default_factory=list)

    @property
    def iterations_root(self) -> Path:
        return self.root / "iterations"

    @property
    def final_root(self) -> Path:
        return self.root / "final"

    def prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.iterations_root.mkdir(parents=True, exist_ok=True)
        self.final_root.mkdir(parents=True, exist_ok=True)

    def original_copy(self) -> Path:
        if self.original_copy_path is None:
            target = self.root / "original" / self.original_image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.original_image, target)
            self.original_copy_path = target
        return self.original_copy_path

    def write_iteration(
        self,
        iteration: int,
        persona_id: str,
        persona_name: str,
        analysis: dict[str, Any],
        memory: str,
        semantic_prompt: str,
        final_prompt: str,
        vision_response: dict[str, Any],
        image_bytes: bytes,
    ) -> IterationArtifact:
        folder = self.iterations_root / slugify_int(iteration)
        folder.mkdir(parents=True, exist_ok=True)
        image_path = folder / f"{slugify_int(iteration)}-{slugify_text(persona_name)}.png"
        image_path.write_bytes(image_bytes)
        (folder / "vision_output.json").write_text(
            json.dumps(vision_response, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        (folder / "memory.txt").write_text(memory, encoding="utf-8")
        (folder / "semantic_prompt.txt").write_text(semantic_prompt, encoding="utf-8")
        (folder / "final_prompt.txt").write_text(final_prompt, encoding="utf-8")
        artifact = IterationArtifact(
            root=folder,
            iteration=iteration,
            persona_id=persona_id,
            persona_name=persona_name,
            analysis=analysis,
            memory=memory,
            semantic_prompt=semantic_prompt,
            final_prompt=final_prompt,
            image_path=image_path,
            vision_response=vision_response,
        )
        self.iterations.append(artifact)
        return artifact

    def write_final(
        self,
        final_image: bytes,
        title: str,
        manifest: dict[str, Any],
        description: str | None = None,
        title_candidates: list[dict[str, str]] | None = None,
    ) -> str:
        self.final_root.mkdir(parents=True, exist_ok=True)
        image_name = (
            f"{slugify_text(title)}-{slugify_text(description)}.png"
            if description
            else f"{slugify_text(title)}.png"
        )
        (self.final_root / image_name).write_bytes(final_image)
        (self.final_root / "final_image.png").write_bytes(final_image)
        (self.final_root / "artwork_title.txt").write_text(title, encoding="utf-8")
        if description:
            (self.final_root / "artwork_description.txt").write_text(description, encoding="utf-8")
        (self.final_root / "artwork_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        if title_candidates is not None:
            (self.final_root / "title_candidates.json").write_text(
                json.dumps(title_candidates, indent=2, ensure_ascii=True), encoding="utf-8"
            )
            self.title_candidates = title_candidates
        self.title = title

    def build_gallery(self) -> None:
        rows = ["<html><body><h1>Echoes of Perception</h1>"]
        rows.append(f"<p>Original: {self.original_copy().relative_to(self.root).as_posix()}</p>")
        for iteration in self.iterations:
            rows.append(
                "<section>"
                f"<h2>{iteration.iteration:02d} - {iteration.persona_name}</h2>"
                f"<img src='../iterations/{iteration.iteration:02d}/{iteration.image_path.name}' width='360'/>"
                f"<pre>{iteration.memory}</pre>"
                f"</section>"
            )
        if self.title:
            rows.append(f"<h2>{self.title}</h2>")
        rows.append("</body></html>")
        (self.final_root / "gallery.html").write_text("\n".join(rows), encoding="utf-8")

    def build_contact_sheet(self) -> None:
        if not self.iterations:
            return
        images = [Image.open(item.image_path).convert("RGB") for item in self.iterations]
        thumb_w, thumb_h = 256, 256
        cols = 4
        rows = (len(images) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 48)), "white")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        for idx, image in enumerate(images):
            thumb = image.copy()
            thumb.thumbnail((thumb_w - 16, thumb_h - 16))
            x = (idx % cols) * thumb_w + 8
            y = (idx // cols) * (thumb_h + 48) + 8
            sheet.paste(thumb, (x, y))
            draw.text((x, y + thumb_h - 2), f"{idx + 1:02d}", fill="black", font=font)
            draw.text(
                (x, y + thumb_h + 10),
                self.iterations[idx].persona_name,
                fill="black",
                font=font,
            )
        sheet.save(self.final_root / "contact_sheet.png")
