# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers", "jinja2", "tokenizers", "sentencepiece", "protobuf"]
# ///
"""Golden renders of the models' chat templates (specs/42, step 5).

For each model, transformers' own apply_chat_template renders every
conversation of conversations.json with each set of flags; the runner's Jinja
interpreter must produce the same text. Run by hand; the templates and the
renders are committed, so the tests need no Python.

    uv run runner/fixtures/chat_templates.py [model ...]

With model names (the keys below), only those are rendered again.
"""

import datetime
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

here = Path(__file__).resolve().parent
out = here.parent / "test" / "resources" / "chat-templates"
models = {
    "qwen3": "Qwen/Qwen3-4B",
    "qwen3.6": "Qwen/Qwen3.6-35B-A3B",
    "qwen3.8": "Qwen/Qwen3.8-Flash-Next",
    "qwen4": "Qwen/Qwen4-35B-A3B",
    "gemma4": "google/gemma-4-26b-a4b-it",
    "gpt-oss": "openai/gpt-oss-20b",
}
conversations = json.loads((here / "conversations.json").read_text())
out.mkdir(parents=True, exist_ok=True)
(out / "conversations.json").write_text((here / "conversations.json").read_text())  # the tests read this copy
flag_sets = [
    {"add_generation_prompt": True},
    {"add_generation_prompt": False},
    {"add_generation_prompt": True, "enable_thinking": False},
]
# Qwen 4 keeps the template of its compatible tokenizer in a folder of its own,
# and sets how hard it thinks with reasoning_effort
subfolders = {"qwen4": "tokenizer-compat"}
extra_flag_sets = {
    "qwen4": [
        {"add_generation_prompt": True, "reasoning_effort": effort} for effort in ("xhigh", "high", "low", "off")
    ]
    + [
        {"add_generation_prompt": True, "enable_thinking": True, "reasoning_effort": "low"},
        {"add_generation_prompt": True, "enable_thinking": False, "reasoning_effort": "high"},
        {"add_generation_prompt": True, "reasoning_effort": "medium"},
        {"add_generation_prompt": True, "preserve_thinking": False},
    ],
}
chosen = sys.argv[1:] or list(models)

for name in chosen:
    repository = models[name]
    tokenizer = AutoTokenizer.from_pretrained(repository, subfolder=subfolders.get(name, ""))
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "template.jinja").write_text(tokenizer.chat_template)
    renders = []
    for conversation in conversations:
        for flags in flag_sets + extra_flag_sets.get(name, []):
            try:
                text = tokenizer.apply_chat_template(
                    conversation["messages"], tools=conversation.get("tools"), tokenize=False, **flags
                )
                renders.append({"conversation": conversation["name"], "flags": flags, "text": text})
            except Exception as error:  # a template may refuse a conversation: that is part of the golden
                renders.append({"conversation": conversation["name"], "flags": flags, "error": str(error)})
    # what apply_chat_template passes besides the conversation: the special
    # tokens as variables, and the date strftime_now reads
    golden = {
        "variables": {k: v for k, v in tokenizer.special_tokens_map.items() if isinstance(v, str)},
        "date": datetime.date.today().isoformat(),
        "renders": renders,
    }
    (folder / "renders.json").write_text(json.dumps(golden, ensure_ascii=False, indent=1))
    print(f"{name}: {len(renders)} renders")
