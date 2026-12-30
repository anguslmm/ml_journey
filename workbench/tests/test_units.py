"""Small checks that don't need a server."""

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from workbench.blocks import Block
from workbench.backends.base import BackendInfo
from workbench.families import text
from workbench.steps import STEPS

TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def chat_tokenizer():
    vocab = {c: i for i, c in enumerate(sorted(set("abcdefghijklmnopqrstuvwxyz |<>_!?.,'")))}
    for t in ["<|user|>", "<|assistant|>", "<|end|>", "<|system|>"]:
        vocab[t] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token=" "))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|end|>", pad_token="<|end|>",
                                  additional_special_tokens=["<|user|>", "<|assistant|>", "<|system|>"])
    tok.chat_template = TEMPLATE
    return tok


def test_chat_template_labels_only_replies():
    tok = chat_tokenizer()
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "arr"}]
    ids, labels = text.render_chat(tok, msgs)
    learned = tok.decode([i for i, l in zip(ids, labels) if l != text.IGNORE]).replace(" ", "")
    assert "arr" in learned and "hi" not in learned


BACKEND = BackendInfo(id="local", name="Here", device="cpu", device_name="cpu", memory_gb=64, peak_tflops=1)


def test_learning_rate_follows_method():
    model = Block(id="m", type="weights", name="M", family="text",
                  attrs={"params": 135_000_000, "layers": 30, "width": 576, "ffn": 1536, "vocab_size": 49152, "context": 2048})
    data = Block(id="d", type="dataset", name="D", family="text", attrs={"format": "chat", "rows": 500})
    train = STEPS["train"]
    full = train.plan({"weights": model, "data": data}, {"method": "full"}, BACKEND)
    lora = train.plan({"weights": model, "data": data}, {"method": "lora"}, BACKEND)
    assert full.settings["learning_rate"] == 2e-5
    assert lora.settings["learning_rate"] == 2e-4
    mine = train.plan({"weights": model, "data": data}, {"method": "lora", "learning_rate": 1e-3}, BACKEND)
    assert mine.settings["learning_rate"] == 1e-3
