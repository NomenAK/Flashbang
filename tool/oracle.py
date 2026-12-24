# Greedy goldens from a reference implementation: a running llama-server over the same GGUF (greedy /completion of
# the same token ids). Writes <out>.json and <out>.txt, the line format of flashbang --mode test --golden.
#   python tool/oracle.py <model package or manifest> <out.json> [--n 48] [--server http://127.0.0.1:8090]
#                         [--long <text file>]   prompts past the QSA indexer's 2051 dense tokens, from a long text
import argparse, json, re, urllib.request
from pathlib import Path
from tok import Tok

PROMPTS = [
    ("chat", [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
     {"enable_thinking": False}),
    ("chat", [{"role": "user", "content": "Write a haiku about graphics cards."}], {}),
    ("chat", [{"role": "user", "content": "Write a Python function that checks whether a number is prime."}],
     {"enable_thinking": False}),
    ("raw", "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick", {}),
    ("raw", "In 1969, Neil Armstrong became the first person to walk on the Moon. The Apollo 11 mission launched from",
     {}),
]


# raw continuations of about 2300, 3000 and 3900 tokens of the text, and a question about a 3300-token excerpt
def long_prompts(tok, path):
    ids = tok.encode(re.sub(r"[ \t]+", " ", Path(path).read_text(encoding="utf-8", errors="replace")))
    part = lambda a, n: tok.decode(ids[a:a + n])
    ask = "Read this excerpt of a technical report, then answer the question after it.\n\n" + part(12000, 3300) + \
          "\n\nWhat are the main design choices described in the excerpt? Answer in two sentences."
    return [("raw", part(0, 2300), {}), ("raw", part(3000, 3000), {}), ("raw", part(7000, 3900), {}),
            ("chat", [{"role": "user", "content": ask}], {"enable_thinking": False})]


def generate(url, prompts, tok, n_new):
    res = []
    for kind, prompt, kw in prompts:
        ids = tok.chat(prompt, **kw) if kind == "chat" else tok.encode(prompt)
        body = {"prompt": ids, "n_predict": n_new, "temperature": 0, "top_k": 1, "samplers": ["top_k"], "return_tokens": True,
                "cache_prompt": False}
        request = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        gen = json.loads(urllib.request.urlopen(request, timeout=1800).read())["tokens"]
        print(repr(tok.decode(ids)[-60:]), "->", repr(tok.decode(gen)), flush=True)
        res.append({"kind": kind, "prompt": prompt, "kw": kw, "ids": ids, "gen": gen})
    return res


def write(out, res):
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"{len(r['ids'])} {len(r['gen'])} " + " ".join(map(str, r["ids"] + r["gen"])) + "\n" for r in res]
    out.with_suffix(".txt").write_text("".join(lines))
    print("wrote", out, out.with_suffix(".txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="the .flashbang.zip (or loose manifest) whose tokenizer and template to use")
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=48, help="tokens to generate per case")
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("--long", help="a long text: long-context cases instead of the short ones")
    ap.add_argument("--plain", type=json.loads, default={"enable_thinking": False},
                    help="the template's switch for the cases without thinking, JSON (Hy: {\"reasoning_effort\": \"no_think\"})")
    a = ap.parse_args()
    tok = Tok(a.model)
    prompts = long_prompts(tok, a.long) if a.long else PROMPTS
    prompts = [(kind, p, a.plain if kw else {}) for kind, p, kw in prompts]
    write(a.out, generate(a.server.rstrip("/"), prompts, tok, a.n))


if __name__ == "__main__":
    main()
