# Echoes of Perception

Echoes of Perception is a generative art tool that repeatedly reinterprets a single image through a sequence of personas.

Each step does two things:

1. A vision model reads the current image through one persona and writes a JSON response with analysis, a memory sentence, and a semantic prompt.
2. An image model generates the next image from that semantic prompt plus the configured art direction.

The generated image becomes the input for the next step. The previous image is never sent to the image model.

## How It Works

- `personas.yaml` defines the available personas.
- `sequence.yaml` defines the order in which personas are executed.
- `config.yaml` defines the models, run settings, and art direction.
- `.env/` stores local API keys as `KEY=VALUE` files.

The default setup uses:

- vision and curator: `gpt-5.4`
- image generation: `gpt-image-2`

## Run

Put your key in `.env/openai.env`:

```env
OPENAI_API_KEY=your-key-here
```

Then run an experiment:

```bash
echoes run --input path/to/image.png
```

The tool writes each run into `results/experiment_###/`.

## Output

Each experiment saves:

- iteration folders in execution order
- each generated image named after the persona used
- final artwork files
- `artwork_manifest.json`
- `gallery.html`
- `contact_sheet.png`

## Changing Personas

To change the artistic behavior, edit only `personas.yaml` and `sequence.yaml`.

### Add or edit a persona

In `personas.yaml`, each persona is data only:

```yaml
personas:
  poet:
    id: poet
    name: Poet
    description: >
      Transform visible reality into metaphor and emotion.
```

The `id` must match the key.

### Change the execution order

In `sequence.yaml`, list the personas in the order you want them executed:

```yaml
name: default
personas:
  - photographer
  - poet
  - dreamer
```

You can:

- remove personas
- reorder personas
- repeat personas
- replace personas
- create multiple sequences

No code changes are needed for those edits.

## Art Direction

`config.yaml` also controls visual identity through the `art_direction` section.

This is separate from persona meaning. Personas influence interpretation and memory. Art direction controls visual appearance such as palette, atmosphere, lighting, texture, contrast, saturation, and aspect ratio.

## Local Secrets

The CLI reads every `KEY=VALUE` file in `.env/` before it loads config. Keep local keys there and out of git.

