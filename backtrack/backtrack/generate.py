"""Sample reasoning traces with whichever engine this machine has."""

import time

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
# Recommended sampling for thinking mode (Qwen3 and the R1 distills both use about these).
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def prompt_text(tok, problem: str) -> str:
    msgs = [{"role": "user", "content": problem + INSTRUCTION}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def pick_engine(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            import vllm  # noqa: F401
            return "vllm"
    except ImportError:
        pass
    try:
        import mlx_lm  # noqa: F401
        return "mlx"
    except ImportError:
        return "hf"


def generate(model: str, problems: list[dict], max_tokens: int, engine: str, seed: int = 0):
    """Yields (problem, response text, number of generated tokens, finished?, seconds)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    prompts = [prompt_text(tok, p["problem"]) for p in problems]
    engine = pick_engine(engine)
    print(f"Generating with {engine}")

    if engine == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(model, dtype="bfloat16", max_model_len=max_tokens + 2048, seed=seed)
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(max_tokens=max_tokens, seed=seed, **SAMPLING))
        dt = (time.time() - t0) / len(prompts)
        for p, o in zip(problems, outs):
            c = o.outputs[0]
            yield p, c.text, len(c.token_ids), c.finish_reason == "stop", dt
        return

    if engine == "mlx":
        import mlx.core as mx
        from mlx_lm import generate as mlx_generate, load
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(seed)
        m, mtok = load(model)
        sampler = make_sampler(temp=SAMPLING["temperature"], top_p=SAMPLING["top_p"], top_k=SAMPLING["top_k"])
        for p, pr in zip(problems, prompts):
            t0 = time.time()
            text = mlx_generate(m, mtok, pr, max_tokens=max_tokens, sampler=sampler)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            yield p, text, n, n < max_tokens, time.time() - t0
        return

    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device).eval()
    torch.manual_seed(seed)
    for p, pr in zip(problems, prompts):
        enc = tok(pr, return_tensors="pt", add_special_tokens=False).to(device)
        t0 = time.time()
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=max_tokens, do_sample=True, pad_token_id=tok.eos_token_id, **SAMPLING)
        new = out[0, enc["input_ids"].shape[1]:]
        finished = bool((new == tok.eos_token_id).any())
        yield p, tok.decode(new, skip_special_tokens=True), int(new.shape[0]), finished, time.time() - t0
