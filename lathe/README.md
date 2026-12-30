# Lathe

Local-first, all-in-one ML lifecycle studio built for Apple Silicon (MLX) first, with a pluggable Compute Driver architecture ready for Google Colab and cloud GPU bursts.

## Quickstart

```bash
cd /Users/angusmclean/Projects/ml_journey/lathe
uv run lathe up
```

Then open **http://127.0.0.1:8420** in your browser.

## CLI Escape Hatch

Every configuration in the UI exports 1:1 to `lathe.yaml`:

```bash
uv run lathe run lathe.yaml
uv run lathe artifacts
uv run lathe hardware
```
