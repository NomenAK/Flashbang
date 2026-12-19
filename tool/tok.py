# The model's tokenizer and chat template in Python, for development tools.
#   Tok(<.flashbang.zip>): the package's assets; Tok(<manifest.txt>): tokenizer.json and generation_config.json in its
#   folder, the template from <manifest name>.chat_template.jinja or chat_template.jinja there
import datetime, json, re, zipfile
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

FIXED_NOW = datetime.datetime(2026, 12, 18)   # what templates' strftime_now() says


def _raise(msg):
    raise ValueError(msg)


class Tok:
    def __init__(self, model):
        model = Path(model)
        if model.suffix == ".zip":
            with zipfile.ZipFile(model) as z:
                tk = Tokenizer.from_str(z.read("tokenizer.json").decode("utf-8"))
                gen = json.loads(z.read("generation_config.json"))
                template = z.read("chat_template.jinja").decode("utf-8")
        else:
            folder = model if model.is_dir() else model.parent
            tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
            gen = json.loads((folder / "generation_config.json").read_text())
            sidecar = Path(str(model).removesuffix(".manifest.txt") + ".chat_template.jinja")
            template = (sidecar if sidecar.is_file() else folder / "chat_template.jinja").read_text(encoding="utf-8")

        # Hugging Face's {% generation %} tags (they mark the assistant's text for training masks) render nothing
        template = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", template)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])   # GLM's {% break %}
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda f: FIXED_NOW.strftime(f)   # (a fixed date: the same prompts every run)
        if "bos_token_id" in gen:   # (Glimmer's template opens with it)
            env.globals["bos_token"] = tk.id_to_token(gen["bos_token_id"])
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: \
            json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

        eos = gen["eos_token_id"]
        self.tk = tk
        self.tmpl = env.from_string(template)
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.vocab_size = tk.get_vocab_size()

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)

    def render(self, messages, add_generation_prompt=True, **kw):
        return self.tmpl.render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)

    def chat(self, messages, **kw):
        return self.encode(self.render(messages, **kw))
