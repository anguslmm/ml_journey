# Workbench

Design, train, evaluate, host and look inside models, on your own computer or a rented GPU. Every technique is real from the start.

Everything is a **block** or a **step**.
- **Blocks:** dataset, tokenizer, architecture, model weights, adapter, grader, report, endpoint, or features found inside a model.
- **Steps:** import, train tokenizer, train, generate, evaluate, merge, host, find features, or your own script.

Steps say what they accept, so any block can go into any step that fits. When something won't work, the app explains why in plain English. Before a run, it estimates the memory, time and cost.

Blocks have a family:
- **text:** language models.
- **image:** diffusion models that draw.
- **multimodal:** models that see pictures and write.

The same steps work across families wherever that makes sense.

## What you can do

- **Start anywhere.**
  - Import a model or dataset from Hugging Face, or upload your own data.
  - Text: .txt, .jsonl, .json and .csv files, with plain text, conversations, or prompt and response pairs.
  - Pictures: a .zip of images, with captions or with a question and answer per picture.
- **Design an architecture.** The designer shapes a Llama-style transformer or a diffusion U-Net. It shows:
  - the layers, and where the parameters go;
  - how much memory the model needs to run and to train.
- **Train.** Pretraining and fine-tuning are the same step.
  - Give it an architecture and it starts from random weights. Give it a model and it fine-tunes, either every weight or a small LoRA adapter.
  - Text: chat data learns only from the assistant's replies.
  - Image: models train from scratch (cosine schedule, v-prediction) or teach a Stable Diffusion-style model your pictures.
  - Multimodal: models learn from pictures with conversations, or from captioned pictures.
  - Every run shows the loss and samples as it goes.
- **Evaluate.**
  - Measure held-out loss and perplexity, or score answers. Scoring can be exact, contains or number matching, or a grader you write in Python.
  - Results come with confidence intervals, and you can compare reports side by side.
- **Host.**
  - Serve any model or adapter behind an OpenAI-compatible API, with streaming. Models that see accept pictures as data URLs.
  - Every request is logged. Rate replies in the playground, then turn the good conversations into a training dataset.
- **Look inside.** For text models:
  - **Logit lens:** what each layer would predict.
  - **Attention maps:** per-head summaries of where each head looks.
  - **Activation patching:** which layer and position carry an answer.
  - **Sparse autoencoders:** find interpretable features in a layer and browse their top examples.
- **Your own code.** A script step runs your Python on any blocks and makes new ones.
- **Compute anywhere.**
  - Runs execute on this computer, on any machine you can SSH into, or on a GPU rented from RunPod in the app.
  - Rented machines have a price cap and are returned when the run ends.

## Research: catching reasoning mistakes as they happen

Eight steps for studying whether a model's internal state reveals a bad reasoning step, and whether
rolling that step back helps more than spending the same tokens another way.

| Step | What it does | Makes |
|---|---|---|
| Solve problems | Several attempts per problem, each checked against the reference answer | traces |
| Split into steps | Cuts each attempt's thinking into steps, and compares ways of cutting | traces in steps |
| Label steps | Restarts from chosen steps many times to measure the chance of success there; finds the step where a solvable problem became hopeless; sorts each trace into a kind (derailed, can't solve, late slip, ...) | labelled traces |
| Record activations | Reads the model's internal state at the end of every step, plus how confident it was writing it | activations |
| Train detector | Trains a probe on those, and always trains confidence-only and position-only baselines on the same split | detector |
| Simulate rollback | Uses restarts already measured to estimate what rolling back would gain, against random and position triggers at the same rate. This is the go/no-go check before spending GPU time | report |
| Solve with rollback | Generates a step at a time; when the trigger fires, erases the step from the model's memory and retries (plain, avoiding the same opening, or pushing away from it). Counts every token, erased ones too | traces |
| Accuracy vs tokens | Plots accuracy against tokens for any results, with majority voting over several attempts as the cost-matched baseline | report |

A pilot: Import `EleutherAI/hendrycks_math` (subset `algebra`, split `test`, Keep only rows where
`level = Level 5`), import a thinking model such as `Qwen/Qwen3-4B`, then Solve problems → Split into steps →
Label steps → Record activations → Train detector → Simulate rollback. On a GPU backend with vLLM
installed (`uv sync --extra gpu`, or automatic on RunPod), sampling is many times faster.

### Words used

- **Trace**: one attempt at a problem, including the thinking before the answer.
- **Step**: a piece of a trace's thinking, usually a paragraph or a few.
- **Rollout / restart**: carrying on from a point in a trace with fresh random sampling, to see whether it still
  reaches the right answer. Many restarts from the same point estimate the **chance of success** there.
- **Activations**: the model's internal vectors after a layer, at one token. A model "thinks" in these.
- **Probe / detector**: a small model (here a weighted sum, or a tiny network) that reads activations and
  outputs a risk score.
- **KV cache**: the model's memory of the text so far, so it doesn't reread everything for each new token.
  **Rollback** removes the last step from it, as if that step was never written.
- **AUROC**: the chance that a random risky step scores higher than a random fine one. 0.5 is guessing, 1 is perfect.
- **Baseline**: a simple method a fancy one has to beat. Here: trace position, model confidence, random triggers,
  and majority voting.
- **Majority vote**: several independent attempts; the most common answer wins. The cost-matched rival
  for any method that spends extra tokens.
- **Calibration error**: how far risk scores are from the real rates (a score of 0.3 should be right 30% of the time).
- **Held-out problems**: problems kept out of training, so scores measure what carries over to new problems.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 20 or newer.

```bash
cd workbench/web && npm install && npm run build && cd ..
uv run workbench serve --open
```

The app opens at http://127.0.0.1:8765.
- Your library lives in `~/.workbench` (change it with `--home`).
- Models are standard Hugging Face folders: text and multimodal models use `transformers` layouts, image models use `diffusers` pipeline folders.
- You can download any block as a zip and use it anywhere.

On a Mac with Apple silicon, training runs on the GPU through PyTorch's MPS backend. With 32 GB, these are realistic:
- LoRA fine-tuning of models up to about 1.5B parameters;
- pretraining small models from scratch;
- LoRA on small vision-language models such as SmolVLM.

To work on the web app with live reload, run the server as above, then run `npm run dev` in `web/`.

### On Google Colab

`colab/Workbench_on_Colab.ipynb` runs the whole workbench on a Colab GPU: open it in Colab (File → Upload notebook),
follow the first cell, run the cells in order, and click **Open the workbench**. The library lives in
`My Drive/workbench` between sessions. To move a block between machines, **Download** it on one and **Upload data**
the zip on the other: the block comes back as it was, with its kind, labels and settings.

## Tests

```bash
uv run pytest
```

The tests start a real server and real worker processes. On the CPU, they:
- pretrain, fine-tune, evaluate, host and inspect tiny models;
- train an image model from scratch, and a LoRA on a tiny Stable Diffusion pipeline;
- fine-tune and host a tiny vision-language model.

Some tests download tiny test models from Hugging Face; set `WORKBENCH_OFFLINE=1` to skip them. The SSH and RunPod tests need a local SSH server: set `WORKBENCH_TEST_SSH=host:port:user:keyfile`. RunPod's API is faked in the tests.

## How it fits together

- `workbench/blocks.py`, `store.py`: block records, runs and events in SQLite, with block files on disk.
- `workbench/steps/`: each step's inputs, settings, checks and estimates (`plan`), and what it does (`run`). Steps hand family-specific work to the families.
- `workbench/families/`: `text.py` covers architectures, the training loop and generation; `image.py` covers diffusion; `multimodal.py` covers vision-language models.
- `workbench/inspect.py`: logit lens, attention, patching and sparse autoencoders, served by the model's own process.
- `workbench/serve_model.py`, `endpoints.py`: hosted models, their request logs and statistics.
- `workbench/server.py`: the API. It never trains; it plans runs and hands them to a backend.
- `workbench/backends/`: where runs execute. `local.py` runs on this computer, `remote.py` over SSH, and `runpod.py` on rented GPUs.
- `workbench/worker.py`: runs one step and reports back over HTTP. It's the same program on every backend.
- `web/`: the React app. It has the library, the workspace graph, the inspector, the live run view, the architecture designer, endpoints and the look-inside views.

## Not yet tested for real

These were built and tested against tiny or faked stand-ins only:
- RunPod rental, tested against a fake RunPod API;
- text-to-image fine-tuning, tested on a tiny random Stable Diffusion pipeline;
- training on a Mac's GPU.

Not built yet:
- learning from preferences or rewards (DPO, RL);
- hosting on rented machines;
- look-inside tools for image and multimodal models.
