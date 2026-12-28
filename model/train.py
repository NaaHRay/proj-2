"""Train a tiny char-level story transformer and export it as tiny.bin.

usage: train.py [--init-only] [--seconds 100]
"""
import os, sys, time, struct, random, math
from functools import partial
import numpy as np
import jax, jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tiny.bin")
CHARS = "\n .,'abcdefghijklmnopqrstuvwxyz"
V, D, H, L, NH, CTX = len(CHARS), 128, 512, 4, 4, 384
EPS = 1e-5

# ---------------------------------------------------------------- data
NAMES = "tom lily ben mia sam anna max lucy tim sara leo emma jack rose finn nora jake ella dan zoe amy pip kate will ruby oscar molly fred daisy hugo".split()
ANIMALS = "dog cat fox bear rabbit mouse frog duck owl bird horse pig goat turtle squirrel wolf lion hen sheep hedgehog".split()
ADJ = "little big small happy brave kind shy clever funny quiet old young gentle curious sleepy".split()
PLACES = ["forest", "garden", "park", "river", "beach", "farm", "hill", "village", "field", "lake", "barn", "meadow", "cave", "market", "old mill"]
OBJ = "ball kite hat boat book drum bell lamp key box basket shell coin toy cup blanket flower stone scarf map".split()
OADJ = "red blue green shiny old tiny golden soft round pretty yellow bright".split()
FOOD = "apple cake pie carrot cookie pear plum sandwich berry muffin".split()
GAMES = ["hide and seek", "in the sun", "with a ball", "by the water", "in the leaves", "a singing game", "tag"]
WEATHER = ["the sun was warm", "the wind was cold", "the rain fell softly", "the sky was blue", "the snow was deep", "the birds were singing", "the clouds were gray"]
FEEL = "happy sad scared proud excited tired glad worried".split()


def art(w): return ("an " if w[0] in "aeiou" else "a ") + w


def story(r):
    c = r.choice
    if r.random() < .5:
        n = c(NAMES); a = c(ANIMALS) if r.random() < .3 else c(["girl", "boy"])
        if a in ("girl", "boy"):
            a = "girl" if n in "lily mia anna lucy sara emma rose nora ella zoe amy kate ruby molly daisy".split() else "boy"
        he, his, him = ("she", "her", "her") if a == "girl" or r.random() < .4 and a != "boy" else ("he", "his", "him")
        who, intro = n, f"{art(c(ADJ))} {a} named {n}"
    else:
        a = c(ANIMALS); he, his, him = c([("he", "his", "him"), ("she", "her", "her")])
        who, intro = "the " + a, f"{art(c(ADJ))} {a}"
    b = c([x for x in ANIMALS if x != a]); B = "the " + b
    p, q = r.sample(PLACES, 2); o = c(OBJ); oa = c(OADJ); oo = f"{oa} {o}"; f = c(FOOD)
    s = [c([f"once there was {intro}.", f"once upon a time there was {intro}.", f"one day {intro} went to the {p}.", f"there once was {intro}."])]
    s.append(c([f"{who} lived near the {p}.", f"{who} loved to play in the {p}.", f"{who} lived in a small house by the {p}."]))
    if r.random() < .5: s.append(c([f"one day, {c(WEATHER)}.", f"it was morning and {c(WEATHER)}."]))
    k = r.randrange(7)
    if k == 0:
        s += [f"{who} had {art(oo)}.", f"{he} took the {o} to the {q}, but {he} lost it.", f"{who} was very sad and began to cry.",
              f"{b and art(b)} came by and asked, what is wrong.", f"i lost my {o}, said {who}.", f"{B} said, don't worry, i will help you.",
              c([f"they looked under a tree and found the {o}.", f"they looked behind a big rock and there was the {o}."]), f"thank you, said {who}."]
    elif k == 1:
        s += [f"one day {who} found {art(oo)} in the {q}.", f"{he} wanted to keep it, but {he} saw {art(b)} looking for something.",
              f"is this your {o}, asked {who}.", f"yes, said {B}, thank you so much.", f"{B} gave {who} {art(f)}.", f"{who} felt proud and happy."]
    elif k == 2:
        s += [f"{who} had a big {f}.", f"{he} met {art(b)} who was very hungry.", f"please may i have some, asked {B}.",
              c([f"{who} said yes and gave {B} half of the {f}.", f"at first {who} said no, but then {he} felt bad and shared the {f}."]), f"they sat together in the {q} and ate."]
    elif k == 3:
        s += [f"{who} went for a walk to the {q}.", f"soon it was dark and {he} could not find the way home.", f"{he} was scared.",
              f"then {he} saw a small light.", f"it was {art(b)} with a lamp.", f"come with me, said {B}, i know the way.", f"{who} followed {B} all the way home.", f"{his} mother gave {him} a big hug."]
    elif k == 4:
        s += [f"{he} wanted to learn to {c(['swim', 'sing', 'climb', 'dance', 'jump', 'paint'])}.", f"{he} tried and tried, but it was too hard.", f"don't give up, said {B}.",
              f"so {who} tried again every day.", f"at last {he} could do it.", f"{B} clapped and cheered."]
    elif k == 5:
        s += [f"one night {he} heard a strange noise in the {q}.", f"what is that, said {who}.", f"{he} walked slowly to look.",
              f"it was only {art(b)} stuck in {c(['the mud', 'a hole', 'a bush', 'a net'])}.", f"please help me, said {B}.", f"{who} pulled and pulled until {B} was free."]
    else:
        s += [f"{who} wanted to give {art(oo)} to {B}.", f"it was a gift for {c(['a birthday', 'a party', 'a good friend'])}.", f"{he} walked past the {q} with the {o} in {his} {c(['bag', 'basket'])}.",
              f"when {B} saw the {o}, {c(['it was a big surprise', 'there was a big smile'])}.", f"this is the best gift, said {B}."]
    if r.random() < .5: s.append(c([f"after that they played {c(GAMES)} until the sun went down.", f"then they went to the {p} to play.", f"{who} was {c(['so happy', 'very glad', 'not sad any more'])}.", f"they shared {art(f)} and laughed."]))
    s.append(c([f"from that day on, {who} and {B} were best friends.", "and they all lived happily ever after.", f"{who} went home and slept very well.", f"{who} learned that it is good to be kind.", f"{who} smiled all the way home."]))
    return " ".join(s)


def corpus(n=2_000_000):
    r = random.Random(1234); out = []; t = 0
    while t < n:
        x = story(r); out.append(x); t += len(x) + 1
    text = "\n".join(out) + "\n"
    ids = np.array([CHARS.index(c) for c in CHARS]); lut = np.zeros(128, np.int32); lut[[ord(c) for c in CHARS]] = ids
    raw = np.frombuffer(text.encode(), np.uint8)
    assert set(text) <= set(CHARS), set(text) - set(CHARS)
    return lut[raw], text


# ---------------------------------------------------------------- model
def init(seed=0):
    r = np.random.default_rng(seed)
    g = lambda o, i, s=.02: jnp.asarray(r.normal(0, s, (o, i)), jnp.float32)
    res = .02 / math.sqrt(2 * L)
    one = lambda: jnp.ones(D, jnp.float32)
    return dict(tok=g(V, D), pos=g(CTX, D), fn=one(), layers=[
        dict(an=one(), wq=g(D, D), wk=g(D, D), wv=g(D, D), wo=g(D, D, res), ffn=one(), w1=g(H, D), w2=g(D, H, res)) for _ in range(L)])


def rms(x, g): return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + EPS) * g


def forward(P, t, off):
    B, T = t.shape; hd = D // NH
    x = P["tok"][t] + P["pos"][off[:, None] + jnp.arange(T)]
    mask = jnp.tril(jnp.ones((T, T), bool))
    sp = lambda y: y.reshape(B, T, NH, hd).transpose(0, 2, 1, 3)
    for l in P["layers"]:
        h = rms(x, l["an"]); q, k, v = (sp(h @ l[n].T) for n in ("wq", "wk", "wv"))
        a = jax.nn.softmax(jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd), -1e9), -1)
        x = x + (a @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ l["wo"].T
        x = x + jax.nn.relu(rms(x, l["ffn"]) @ l["w1"].T) @ l["w2"].T
    return rms(x, P["fn"]) @ P["tok"].T


def loss_fn(P, b, off):
    lp = jax.nn.log_softmax(forward(P, b[:, :-1], off))
    return -jnp.take_along_axis(lp, b[:, 1:, None], -1).mean()


@jax.jit
def step(P, m, v, b, off, lr, i):
    tm = jax.tree_util.tree_map
    l, g = jax.value_and_grad(loss_fn)(P, b, off)
    gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g))); s = jnp.minimum(1., 1. / (gn + 1e-6))
    g = tm(lambda x: x * s, g)
    m = tm(lambda a, x: .9 * a + .1 * x, m, g); v = tm(lambda a, x: .99 * a + .01 * x * x, v, g)
    P = tm(lambda p, a, c: p - lr * (a / (1 - .9 ** i)) / (jnp.sqrt(c / (1 - .99 ** i)) + 1e-8), P, m, v)
    return P, m, v, l


# ---------------------------------------------------------------- file format
ORDER = [("an", (D,)), ("wq", (D, D)), ("wk", (D, D)), ("wv", (D, D)), ("wo", (D, D)), ("ffn", (D,)), ("w1", (H, D)), ("w2", (D, H))]


def export(P, path=OUT):
    def F(x): return np.asarray(x, "<f4").tobytes()
    def Q(x):
        x = np.asarray(x, np.float32); s = max(float(np.abs(x).max()) / 127, 1e-12)
        return struct.pack("<f", s) + np.clip(np.rint(x / s), -127, 127).astype(np.int8).tobytes()
    o = [b"RADM", struct.pack("<7I", 1, V, D, H, L, NH, CTX), CHARS.encode("ascii"), Q(P["tok"]), Q(P["pos"])]
    for l in P["layers"]: o += [(F if len(s) == 1 else Q)(l[n]) for n, s in ORDER]
    o.append(F(P["fn"]))
    with open(path + ".tmp", "wb") as f: f.write(b"".join(o))
    os.replace(path + ".tmp", path)


def load(path=OUT):
    b = open(path, "rb").read(); assert b[:4] == b"RADM"
    assert struct.unpack_from("<7I", b, 4) == (1, V, D, H, L, NH, CTX); p = 32 + V
    def rd(s):
        nonlocal p
        n = int(np.prod(s))
        if len(s) == 1: x = np.frombuffer(b, "<f4", n, p); p += 4 * n
        else: x = struct.unpack_from("<f", b, p)[0] * np.frombuffer(b, np.int8, n, p + 4).astype(np.float32); p += 4 + n
        return jnp.asarray(x.reshape(s))
    P = dict(tok=rd((V, D)), pos=rd((CTX, D)))
    P["layers"] = [{n: rd(s) for n, s in ORDER} for _ in range(L)]; P["fn"] = rd((D,)); assert p == len(b)
    return P


@jax.jit
def next_id(P, t, n): return jnp.argmax(forward(P, t, jnp.zeros(1, jnp.int32))[0, n - 1])


def generate(P, prompt, n=300):
    t = np.zeros((1, CTX), np.int32); k = len(prompt); t[0, :k] = [CHARS.index(c) for c in prompt]
    for i in range(k, k + n): t[0, i] = int(next_id(P, t, i))
    return "".join(CHARS[c] for c in t[0, :k + n])


def main():
    P = init()
    print("params", sum(x.size for x in jax.tree_util.tree_leaves(P)), flush=True)
    if "--init-only" in sys.argv: export(P); return
    secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 100.
    data, text = corpus(); starts = np.concatenate([[0], np.flatnonzero(data == 0) + 1]); starts = starts[starts < len(data) - CTX - 2]
    print("corpus", len(text), "\n" + text[:500], flush=True)
    r = np.random.default_rng(0); m = jax.tree_util.tree_map(jnp.zeros_like, P); v = m
    t0 = time.time(); i = 0; ema = None; last = t0
    while (el := time.time() - t0) < secs:
        fr = el / secs
        B, T = (16, 128) if fr < .6 else (6, CTX)  # short crops first, then full context
        s = r.integers(0, len(data) - T - 1, B); off = r.integers(0, CTX - T + 1, B)
        k = B // 3; s[:k] = r.choice(starts, k); off[:k] = 0  # generation starts at pos 0 on a story start
        lr = 3e-3 * min(1, (i + 1) / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * fr)))
        i += 1
        P, m, v, l = step(P, m, v, data[s[:, None] + np.arange(T + 1)], off.astype(np.int32), lr, float(i))
        l = float(l); ema = l if ema is None else .97 * ema + .03 * l
        if time.time() - last > 8: last = time.time(); print(f"{last-t0:.0f}s step {i} loss {ema:.3f}", flush=True); export(P)
    export(P); print(f"done {time.time()-t0:.1f}s steps {i} final loss {ema:.4f}", flush=True)
    P = load()
    with open(os.path.join(HERE, "samples.txt"), "w") as f:
        for p in ["once there was a ", "one day a little fox ", "once upon a time there was a girl named "]:
            x = generate(P, p); print("---\n" + x, flush=True); f.write(x + "\n\n---\n\n")


if __name__ == "__main__": main()
