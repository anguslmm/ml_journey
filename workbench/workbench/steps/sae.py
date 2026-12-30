"""Train a sparse autoencoder on one layer of a model, to find the features it uses."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from ..families import text
from ..families.text_data import load_rows
from .base import Estimate, Issue, RunContext, Setting, Slot, Step, StopRequested

WINDOW_BEFORE, WINDOW_AFTER, TOP_EXAMPLES = 12, 3, 8


class TrainSAE(Step):
    kind = "train_sae"
    label = "Find features"
    summary = ("Train a sparse autoencoder on one layer, splitting its activity into features that are each "
               "active on a few kinds of text. Then browse what each feature responds to.")
    slots = [
        Slot("model", "Model", ["weights", "adapter"], "The model to look inside."),
        Slot("data", "Text", ["dataset"], "Text to run through the model. Features only show up if the text has them."),
    ]
    makes = ["sae"]

    def settings(self, inputs):
        layers = None
        m = inputs.get("model")
        if m is not None:
            layers = m.attrs.get("layers")
        return [
            Setting("layer", "Layer", "int", (layers // 2) if layers else 4,
                    "Which layer's output to study. Middle layers tend to hold the most interesting, abstract features.",
                    min=0, max=200),
            Setting("expansion", "Features per dimension", "int", 8,
                    "The dictionary has this many times more features than the layer is wide. More features find finer "
                    "distinctions, but take longer and leave more unused.", min=1, max=64),
            Setting("sparsity", "Sparsity", "float", 3.0,
                    "How strongly to push each token to use few features. Higher gives cleaner features but rougher "
                    "reconstructions.", min=0.0, max=100.0),
            Setting("tokens", "Tokens to collect", "int", 100_000,
                    "How many tokens of activity to learn from. More gives better features.", min=1_000, max=50_000_000),
            Setting("epochs", "Passes", "int", 4, "How many times to go through the collected tokens.", min=1, max=100),
            Setting("learning_rate", "Learning rate", "float", 1e-3, "", min=1e-6, max=1.0, advanced=True),
            Setting("context", "Context", "int", 128, "Tokens per text chunk.", min=16, max=4096, advanced=True),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        m, d = inputs["model"], inputs["data"]
        issues = []
        layers = m.attrs.get("layers")
        if layers and int(settings["layer"]) >= layers:
            issues.append(Issue("error", f"{m.name} has layers 0 to {layers - 1}.", "layer"))
        width = m.attrs.get("width") or 0
        n = int(settings["tokens"])
        mem = n * width * 4 / 1e9
        if mem > max(2.0, (backend.memory_gb or 8) * 0.4):
            issues.append(Issue("warning", f"Collecting {n:,} tokens takes about {mem:.1f} GB. Collect fewer.", "tokens"))
        est = Estimate(memory_gb=round(mem + 1, 1), tokens=n)
        if width:
            est.assumptions.append(f"{width * int(settings['expansion']):,} features of width {width}.")
        return (f"Find {width * int(settings['expansion']):,} features in layer {settings['layer']} of {m.name}, "
                f"using {n:,} tokens from {d.name}."), issues, est

    def run(self, ctx: RunContext) -> None:
        import torch
        from safetensors.torch import save_file

        from ..inspect import SAE, Capture, parts

        s = ctx.settings
        mblock, dblock = ctx.inputs["model"], ctx.inputs["data"]
        device = text.pick_device(ctx.device)
        torch.manual_seed(0)
        ctx.stage("Loading the model")
        model, tok = text.load_model(mblock, ctx.get_block, device, trainable=False)
        model.eval()
        layers = parts(model)["layers"]
        L = int(s["layer"])
        if L >= len(layers):
            raise ValueError(f"{mblock.name} has layers 0 to {len(layers) - 1}.")

        # 1. Run text through the model and keep the layer's output for every token.
        ctx.stage("Collecting activity")
        rows = load_rows(Path(dblock.path))
        random.Random(0).shuffle(rows)
        context, want = int(s["context"]), int(s["tokens"])
        acts, seqs = [], []
        total = 0
        with Capture(layers) as cap, torch.no_grad():
            for row in rows:
                body = text.plain_prompt(tok, row["messages"]) + row["messages"][-1]["content"] \
                    if "messages" in row else text.row_text(row)
                ids = tok.encode(body, add_special_tokens=False)
                if tok.bos_token_id is not None:
                    ids = [tok.bos_token_id] + ids
                for start in range(0, len(ids), context):
                    chunk = ids[start:start + context]
                    if len(chunk) < 4:
                        continue
                    model(input_ids=torch.tensor([chunk], device=device))
                    a = cap.acts[L][0].float().cpu()
                    # A model's first position, whatever token is there, acts as a resting place for
                    # attention and can be a hundred times larger than the rest. Leave it out, or the
                    # dictionary spends itself rebuilding those few giant vectors.
                    acts.append(a[1:])
                    seqs.append((chunk, 1))
                    total += a.shape[0] - 1
                    if total >= want:
                        break
                ctx.emit("progress", {"done": min(total, want), "total": want, "unit": "tokens"})
                if total >= want or ctx.should_stop():
                    break
        if ctx.should_stop():
            raise StopRequested()
        if total < 1000:
            raise ValueError(f"Only {total:,} tokens were collected; use more text.")
        X = torch.cat(acts)[:want]
        # Scale so the average activation has length sqrt(width), which keeps the sparsity setting
        # meaning the same thing across models.
        d_model = X.shape[1]
        scale = math.sqrt(d_model) / X.norm(dim=1).mean().item()
        X = X * scale
        ctx.log(f"Collected {X.shape[0]:,} tokens of width {d_model}.")

        # 2. Train the autoencoder.
        ctx.stage("Training")
        d_sae = d_model * int(s["expansion"])
        sae = SAE(d_model, d_sae).to(device)
        with torch.no_grad():
            sae.b_dec.copy_(X.median(0).values.to(device))
        opt = torch.optim.Adam(sae.parameters(), lr=float(s["learning_rate"]), betas=(0.9, 0.999))
        batch = 1024
        steps = max(1, int(s["epochs"]) * X.shape[0] // batch)
        warm = max(1, steps // 20)
        l1 = float(s["sparsity"])
        var = (X - X.mean(0)).pow(2).sum(1).mean().item()
        fired = torch.zeros(d_sae, device=device)
        t0 = time.time()
        for step in range(steps):
            idx = torch.randint(0, X.shape[0], (batch,))
            x = X[idx].to(device)
            x_hat, f = sae(x)
            mse = (x_hat - x).pow(2).sum(1).mean()
            # Weight each feature's activity by its decoder length so shrinking the decoder can't cheat.
            sparsity = (f * sae.W_dec.norm(dim=1)).sum(1).mean()
            coef = l1 * min(1.0, (step + 1) / warm)  # ease sparsity in, so features form before they're pruned
            loss = mse + coef * sparsity
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = float(s["learning_rate"]) * min(1.0, 5 * (steps - step) / steps)  # decay over the last fifth
            opt.step()
            fired += (f > 0).float().sum(0).detach()
            if step % 20 == 0 or step == steps - 1:
                l0 = (f > 0).float().sum(1).mean().item()
                explained = 1 - mse.item() / var
                ctx.emit("metric", {"step": step + 1, "steps": steps, "loss": loss.item(), "l0": l0,
                                    "explained": explained, "elapsed": time.time() - t0})
            if ctx.should_stop():
                raise StopRequested()

        # 3. Describe each feature by the text that makes it fire most.
        ctx.stage("Finding examples for each feature")
        sae.eval()
        n = X.shape[0]
        top_v = torch.full((d_sae, TOP_EXAMPLES), -1.0)
        top_i = torch.zeros((d_sae, TOP_EXAMPLES), dtype=torch.long)
        counts = torch.zeros(d_sae)
        sse = 0.0
        with torch.no_grad():
            for start in range(0, n, 4096):
                x = X[start:start + 4096].to(device)
                x_hat, f = sae(x)
                sse += (x_hat - x).pow(2).sum().item()
                f = f.cpu()
                counts += (f > 0).float().sum(0)
                vals, where = f.topk(min(TOP_EXAMPLES, f.shape[0]), dim=0)  # per feature, best in this block
                both_v = torch.cat([top_v, vals.T], 1)
                both_i = torch.cat([top_i, (where + start).T], 1)
                best = both_v.topk(TOP_EXAMPLES, dim=1)
                top_v, top_i = best.values, both_i.gather(1, best.indices)
        # Map each collected token back to its text, to show the context around it.
        where_from = []
        for si, (chunk, skip) in enumerate(seqs):
            where_from.extend((si, pos) for pos in range(skip, len(chunk)))
        features = []
        for fi in range(d_sae):
            if counts[fi] == 0:
                continue
            examples = []
            for v, ti in zip(top_v[fi].tolist(), top_i[fi].tolist()):
                if v <= 0 or ti >= len(where_from):
                    continue
                si, pos = where_from[ti]
                chunk = seqs[si][0]
                lo, hi = max(0, pos - WINDOW_BEFORE), min(len(chunk), pos + WINDOW_AFTER + 1)
                examples.append({"before": tok.decode(chunk[lo:pos]), "token": tok.decode([chunk[pos]]),
                                 "after": tok.decode(chunk[pos + 1:hi]), "act": round(v, 3)})
            features.append({"id": fi, "freq": round(counts[fi].item() / n, 5), "max": round(top_v[fi, 0].item(), 3),
                             "examples": examples})
        dead = d_sae - len(features)
        explained = 1 - sse / n / var
        l0 = counts.sum().item() / n
        out = ctx.new_block("sae", s.get("output_name") or f"Features in layer {L} of {mblock.name}", mblock.family or "text",
                            {"model_id": mblock.id, "model_name": mblock.name, "layer": L, "d_model": d_model, "d_sae": d_sae,
                             "alive": len(features), "dead": dead, "l0": round(l0, 1), "explained": round(explained, 3),
                             "tokens": n})
        folder = Path(out.path)
        save_file({k: v.detach().cpu().contiguous() for k, v in sae.state_dict().items()}, str(folder / "sae.safetensors"))
        (folder / "config.json").write_text(json.dumps({"d_model": d_model, "d_sae": d_sae, "layer": L, "scale": scale,
                                                         "model_id": mblock.id}))
        features.sort(key=lambda f: -f["freq"])
        (folder / "features.json").write_text(json.dumps(features, ensure_ascii=False))
        ctx.log(f"{len(features):,} features in use, {dead:,} never fired. Each token uses about {l0:.0f}; "
                f"together they rebuild {explained:.0%} of the layer's activity.")
        if dead > d_sae * 0.5:
            ctx.log("Over half the features never fired. Lower the sparsity, or collect more tokens.")
