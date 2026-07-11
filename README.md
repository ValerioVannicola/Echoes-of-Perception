# Echoes of Perception

Experimental generative art pipeline for chained image reinterpretation.

## Config

- `config.yaml`
- `personas.yaml`
- `sequence.yaml`

## Run

```bash
echoes run --input path/to/image.png
```

The CLI writes each experiment under `results/`.

Put local API keys in `.env/openai.env` as `KEY=VALUE` pairs. The CLI loads that folder automatically.
