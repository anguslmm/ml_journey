# Workbench

Design, train and inspect models on your own computer, with every technique real from the start.

Everything is a **block** (a dataset, tokenizer, architecture, model weights, adapter or report) or a **step** (import, train tokenizer, train, generate). Steps say what they accept, so any block can go into any step that fits, and the app explains in plain English when something won't work and roughly what a run will cost in memory and time.

Pretraining and fine-tuning are the same Train step: give it an architecture and it starts from random weights; give it a model and it fine-tunes, either all weights or a small LoRA adapter.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 20 or newer.

```bash
cd workbench/web && npm install && npm run build && cd ..
uv run workbench serve --open
```

The app opens at http://127.0.0.1:8765. Your library lives in `~/.workbench` (change with `--home`). Trained models are standard Hugging Face folders: download any block as a zip and load it with `transformers` anywhere.

On a Mac with Apple silicon, training runs on the GPU through PyTorch's MPS backend. With 32 GB, LoRA fine-tuning of models up to about 1.5B parameters and pretraining small models from scratch are realistic.

To work on the web app with live reload, run the server as above and `npm run dev` in `web/`.

## Tests

```bash
uv run pytest
```

The tests start a real server and real worker processes, then pretrain, fine-tune and cancel tiny models on the CPU. They take under a minute.

## How it fits together

- `workbench/blocks.py`, `store.py`: block records, runs and events in SQLite; block files on disk.
- `workbench/steps/`: each step's inputs, settings, checks and estimates (`plan`), and what it does (`run`).
- `workbench/families/text.py`: the text model family: architectures, the training loop, generation.
- `workbench/server.py`: the API. It never trains; it plans runs and hands them to a backend.
- `workbench/backends/`: where runs execute. `local.py` runs workers on this computer.
- `workbench/worker.py`: runs one step and reports back over HTTP, so remote backends can use the same program.
- `web/`: the React app: library, workspace graph, inspector and live run view.

## Not yet

Importing from Hugging Face is written but untested here. Learning from preferences or rewards, evaluation, hosting, rented GPUs, interpretability tools and image models are later milestones.
