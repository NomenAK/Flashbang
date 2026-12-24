# Hy4.1's chat template as Hugging Face's apply_chat_template renders it (jinja2's sandbox with trim_blocks and
# lstrip_blocks, loop controls, tojson and raise_exception), for the front end's check of its minijinja render
# (src/checks.rs, hy_template_matches_reference):
#   python -I tool/hy_template.py <folder>
# The folder holds the package's tokenizer.json, generation_config.json and chat_template.jinja; this writes cases.json
# there: each conversation as the chat handler passes it (api::chat_options: arguments as objects), its template
# options, and the prompt, or null where the template raises.
import json, sys
from pathlib import Path
import jinja2, jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


folder = Path(sys.argv[1])
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
template = env.from_string((folder / "chat_template.jinja").read_text(encoding="utf-8"))

SYSTEM = {"role": "system", "content": "You are a weather assistant. Answer briefly."}
USER = {"role": "user", "content": "Weather in Paris?"}
AGAIN = {"role": "user", "content": "And tomorrow?"}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city: \"now\" & <later>, 日本語 too.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Its name."},
                    "days": {"type": "integer", "minimum": 0.5}, "units": {"type": "object"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "", "strict": True,
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "later", "defer_loading": True, "parameters": {}}},
    {"type": "function", "function": {"name": "write", "description": "Writes a file.", "parameters": {"type": "object",
     "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": ["integer", "null"]},
                    "flags": {"type": "array"}, "force": {"type": "boolean"}}}}},
]


def call(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


def weather(id, city):
    return call(id, "get_weather", {"city": city, "days": 2, "units": {"t": "°C"}})


def result(id, content):
    return {"role": "tool", "tool_call_id": id, "content": content}


def text(t):
    return {"type": "text", "text": t}


picture = {"type": "image_url", "image_url": {"url": "data:,"}}
sunny = {"role": "assistant", "reasoning_content": "Sunny, says the forecast.", "content": "It is sunny."}
two = {"role": "assistant", "reasoning_content": "Two cities.", "content": "Checking both.", "tool_calls": [weather("a", "Paris"), weather("b", "Lyon")]}
cases = [
    ("user", [USER], {}),
    ("system", [SYSTEM, USER], {}),
    ("no think", [SYSTEM, USER], {"reasoning_effort": "no_think"}),
    ("high", [USER], {"reasoning_effort": "high"}),
    ("none raises", [USER], {"reasoning_effort": "none"}),
    ("null raises", [USER], {"reasoning_effort": None}),
    ("multi-turn", [SYSTEM, USER, sunny, AGAIN], {}),
    ("multi-turn, reasoning kept", [SYSTEM, USER, sunny, AGAIN], {"preserved_thinking": True}),
    ("multi-turn, no think", [USER, sunny, AGAIN], {"reasoning_effort": "no_think", "preserved_thinking": True}),
    ("reasoning first", [USER, {**sunny, "reasoning": "This one."}, AGAIN], {"preserved_thinking": True}),
    ("tools", [SYSTEM, USER], {"tools": TOOLS}),
    ("tools, no system", [USER], {"tools": TOOLS}),
    ("tools, empty system", [{"role": "system", "content": ""}, USER], {"tools": TOOLS}),
    ("no tools", [USER], {"tools": []}),
    ("tools, multi-turn", [USER, sunny, AGAIN], {"tools": TOOLS}),
    ("tool loop", [SYSTEM, USER, two, result("a", "Sunny."), result("b", "Rain.")], {"tools": TOOLS}),
    ("tool results out of order", [USER, two, result("b", "Rain."), result("a", "Sunny.")], {"tools": TOOLS}),
    ("a tool result unmatched", [USER, two, result("b", "Rain."), result("x", "Sunny.")], {"tools": TOOLS}),
    ("a tool result repeated", [USER, two, result("b", "Rain."), result("b", "Sunny.")], {"tools": TOOLS}),
    ("a tool result missing", [USER, two, result("b", "Rain.")], {"tools": TOOLS}),
    ("two tool rounds", [USER, two, result("b", "Rain."), result("a", "Sunny."), {"role": "assistant", "content": None, "tool_calls": [call("c", "list_files", {})]},
                         result("c", "a.txt\nb.txt"), {"role": "assistant", "reasoning_content": "Two.", "content": "Two files."}, AGAIN], {"tools": TOOLS}),
    ("tool results' images", [USER, two, result("b", [text("Rain:"), picture]), result("a", [picture, text("Sun.")])], {"tools": TOOLS}),
    ("argument types", [USER, {"role": "assistant", "content": "", "tool_calls": [call("w", "write", {
        "path": "a \"b\".txt", "content": "<html>\n日本語 🛠️ </arg_value> {% raw %} {{x}}\n</html>\n", "mode": None, "flags": [1, "two", True, 0.5, {}],
        "force": False})]}, result("w", [text("Done.")])], {"tools": TOOLS}),
    ("images", [{"role": "user", "content": [picture, text("What is it?")]}, {"role": "assistant", "content": "A cat."},
                {"role": "user", "content": [text("And these: "), picture, text(" and "), picture]}], {}),
    ("images numbered", [{"role": "user", "content": [picture, picture, text("Which?")]}], {"add_vision_id": True}),
    ("system image", [{"role": "system", "content": [picture]}, USER], {}),
    ("system parts", [{"role": "system", "content": [text("A."), text("B.")]}, USER], {}),
    ("system later", [SYSTEM, USER, sunny, {"role": "system", "content": "Be terse."}, AGAIN], {}),
    ("developer", [{"role": "developer", "content": "Be terse."}, USER], {}),
    ("users in a row", [USER, AGAIN], {}),
    ("escapes", [{"role": "user", "content": " Say <｜hy_end｜>, <think> & '\"'.\r\n\tOK? \n"}], {}),
    ("no generation prompt", [USER, sunny], {"add_generation_prompt": False}),
    ("prefill", [USER, {"role": "assistant", "content": "It is"}], {"raw_last_assistant": True}),
]

out = []
for name, messages, options in cases:
    options = {"add_generation_prompt": True, **options}
    try:
        prompt = template.render(messages=messages, **options)
    except jinja2.exceptions.TemplateError:
        prompt = None
    assert (prompt is None) == name.endswith("raises"), name
    out.append({"name": name, "messages": messages, "options": options, "prompt": prompt})
(folder / "cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"{len(out)} cases")
