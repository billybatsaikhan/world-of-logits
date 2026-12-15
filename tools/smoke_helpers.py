"""Tiny random Qwen3 and a character tokenizer, only for checking that the notebook runs end to end."""
import random
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CHARS = list("0123456789+-*/=.:, ?\nabcdefghijklmnopqrstuvwxyzAnswer$")


class Enc:
    def __init__(self, ids):
        self.input_ids = ids


class CharTok:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"

    def __init__(self):
        self.vocab = {c: i + 2 for i, c in enumerate(dict.fromkeys(CHARS))}
        self.inv = {i: c for c, i in self.vocab.items()}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return msgs[-1]["content"][-40:] + "\n"

    def __call__(self, text, add_special_tokens=False):
        return Enc([self.vocab.get(c, 2) for c in text.lower()])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.inv.get(int(i), "") for i in ids)


def load_model(name):
    tok = CharTok()
    cfg = Qwen3Config(vocab_size=len(tok.vocab) + 2, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = 1
    return tok, model, "cpu"


def load_questions():
    random.seed(0)
    out = []
    for _ in range(40):
        a, b = random.randint(1, 9), random.randint(1, 9)
        out.append((f"what is {a} + {b}?", str(a + b)))
    return out
