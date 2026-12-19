# Muse Glimmer 1.5's chat template as Hugging Face's apply_chat_template renders it (jinja2's sandbox with trim_blocks
# and lstrip_blocks, the {% generation %} extension, loop controls, tojson, raise_exception, strftime_now and the special
# tokens), for the front end's check of its minijinja render (fe/src/checks.rs, glimmer_template_matches_reference):
#   python -I tool/glimmer_template.py <folder>
# The folder holds the package's tokenizer.json, generation_config.json and chat_template.jinja; this writes cases.json
# there: each conversation as the chat handler passes it (api::chat_options: arguments as objects), its template
# options, and the prompt. Every case gives current_date but one, rendered today (its date in "today").
import json, sys
from datetime import datetime
from pathlib import Path
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Generation(Extension):   # transformers' AssistantTracker, not tracking: renders its body
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


folder = Path(sys.argv[1])
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
template = env.from_string((folder / "chat_template.jinja").read_text(encoding="utf-8"))
added = {t["id"]: t["content"] for t in json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]}
bos = added[json.loads((folder / "generation_config.json").read_text())["bos_token_id"]]
special = {"bos_token": bos, "eos_token": "<|end_of_text|>", "pad_token": "<|finetune_right_pad|>"}

DATE = "2026-12-18"
SYSTEM = {"role": "system", "content": "You are a weather assistant. Answer briefly."}
USER = {"role": "user", "content": "Weather in Paris?"}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city, today and the next days.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Its name."},
                    "days": {"type": "integer"}, "units": {"type": "object"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "ping", "parameters": {}}},
    {"type": "function", "function": {"name": "write", "description": "Writes a file.", "parameters": {"type": "object",
     "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": ["integer", "null"]},
                    "flags": {"type": "array"}, "force": {"type": "boolean"}}}}},
]


def call(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


def weather(id, city):
    return call(id, "get_weather", {"city": city, "days": 2, "units": {"t": "°C"}})


picture = {"type": "image_url", "image_url": {"url": "data:,"}}
cases = [
    ("user", [USER], {}),
    ("system", [SYSTEM, USER], {}),
    *((f"effort {e}", [SYSTEM, USER], {"reasoning_effort": e}) for e in ["low", "medium", "high", "xhigh"]),
    ("system sets the strength", [{"role": "system", "content": "Reasoning effort: low. Reasoning Effort matters."}, USER], {}),
    ("developer first", [{"role": "developer", "content": "Be terse."}, USER], {}),
    ("history with reasoning", [SYSTEM, USER, {"role": "assistant", "reasoning_content": "Sunny, says the forecast.",
                                                  "content": "It is sunny."}, {"role": "user", "content": "And tomorrow?"}], {}),
    ("tools offered", [SYSTEM, USER], {"tools": TOOLS}),
    ("no tools", [USER], {"tools": []}),
    ("tool loop", [SYSTEM, USER, {"role": "assistant", "reasoning_content": "Two cities.", "content": "Checking both.",
                                  "tool_calls": [weather("call_1", "Paris"), weather("call_2", "Lyon")]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."},
                   {"role": "tool", "tool_call_id": "call_2", "content": "Rain."}], {"tools": TOOLS}),
    ("tool loop answered", [USER, {"role": "assistant", "content": "", "tool_calls": [call("c1", "list_files", {})]},
                            {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"},
                            {"role": "assistant", "reasoning_content": "Two.", "content": "Two files."},
                            {"role": "user", "content": "Thanks!"}], {"tools": TOOLS, "reasoning_effort": "high"}),
    ("tool result by name", [USER, {"role": "assistant", "content": None, "tool_calls": [weather("x", "Paris")]},
                             {"role": "tool", "name": "get_weather", "content": "Sunny."}], {"tools": TOOLS}),
    ("argument types", [USER, {"role": "assistant", "content": "", "tool_calls": [call("w", "write", {
        "path": "a \"b\".txt", "content": "<html>\n日本語 🛠️ <|eot|> <image>\n</html>\n", "mode": None, "flags": [1, "two", True],
        "force": False})]}, {"role": "tool", "tool_call_id": "w", "content": [{"type": "text", "text": "Done."}]}], {"tools": TOOLS}),
    ("images", [{"role": "user", "content": [picture, {"type": "text", "text": "What is it?"}]},
                {"role": "assistant", "content": "A cat."},
                {"role": "user", "content": [{"type": "text", "text": "And these: "}, picture, {"type": "text", "text": " and "}, picture]}], {}),
    ("escapes", [{"role": "user", "content": "Say <|eot|>, <|start|>, <image> and <video>.\r\nOK?"}], {}),
    ("system later", [SYSTEM, USER, {"role": "assistant", "content": "Sunny."}, {"role": "system", "content": "Be terse."},
                      {"role": "user", "content": "Again?"}], {}),
    ("users in a row", [USER, {"role": "user", "content": "And Lyon?"}], {}),
    ("no generation prompt", [USER, {"role": "assistant", "reasoning_content": "Easy.", "content": "Sunny."}],
     {"add_generation_prompt": False}),
    ("today", [USER], {}),
]

out = []
for name, messages, options in cases:
    options = {"add_generation_prompt": True, **options}
    if name != "today":
        options["current_date"] = DATE
    kwargs = {"tools": None, "documents": None, **special, **options}
    case = {"name": name, "messages": messages, "options": options, "prompt": template.render(messages=messages, **kwargs)}
    if name == "today":
        case["today"] = datetime.now().strftime("%Y-%m-%d")
    out.append(case)
(folder / "cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"{len(out)} cases")
