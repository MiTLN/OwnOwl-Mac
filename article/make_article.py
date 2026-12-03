"""Builds article/article.html (inline SVG charts) from measured results; print to PDF with headless Chrome.
Only results and verification methods are described, not how the engine works."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.join(HERE, "..", "review")
C1, C2, GRAY, INK, INK2, MUTED, GRID = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#52514e", "#8a8985", "#e6e5e0"
FONT = "font-family='Inter, -apple-system, Helvetica, Arial, sans-serif'"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def hbar(rows, unit, xmax, w=640, label_w=250, title=""):
    """rows: (label, sublabel, value, color, value_text)"""
    bh, gap, top = 22, 16, 8
    h = top + len(rows) * (bh + gap) + 24
    pw = w - label_w - 70
    s = [f"<svg viewBox='0 0 {w} {h}' width='100%' {FONT} role='img' aria-label='{esc(title)}'>"]
    for t in range(0, int(xmax) + 1, max(1, int(xmax) // 5 if xmax > 10 else 1)):
        x = label_w + pw * t / xmax
        s.append(f"<line x1='{x:.1f}' y1='{top - 4}' x2='{x:.1f}' y2='{h - 22}' stroke='{GRID}' stroke-width='1'/>")
        s.append(f"<text x='{x:.1f}' y='{h - 6}' font-size='11' fill='{MUTED}' text-anchor='middle'>{t}</text>")
    s.append(f"<text x='{w - 4}' y='{h - 6}' font-size='11' fill='{MUTED}' text-anchor='end'>{esc(unit)}</text>")
    for i, (lab, sub, v, col, vt) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = max(2, pw * v / xmax)
        s.append(f"<text x='{label_w - 10}' y='{y + 10}' font-size='12.5' fill='{INK}' text-anchor='end' font-weight='600'>{esc(lab)}</text>")
        s.append(f"<text x='{label_w - 10}' y='{y + 24}' font-size='11' fill='{INK2}' text-anchor='end'>{esc(sub)}</text>")
        s.append(f"<path d='M{label_w},{y} h{bw - 4:.1f} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h{-(bw - 4):.1f} z' fill='{col}'/>")
        s.append(f"<text x='{label_w + bw + 8:.1f}' y='{y + 15}' font-size='12.5' fill='{INK}' font-weight='600'>{esc(vt)}</text>")
    s.append("</svg>")
    return "".join(s)


def grouped(cats, series, ymax, unit, w=640, h=260):
    """series: (name, color, values)"""
    l, r, t, b = 40, 10, 10, 54
    pw, ph = w - l - r, h - t - b
    s = [f"<svg viewBox='0 0 {w} {h}' width='100%' {FONT} role='img'>"]
    for v in range(0, int(ymax) + 1, 2):
        y = t + ph * (1 - v / ymax)
        s.append(f"<line x1='{l}' y1='{y:.1f}' x2='{w - r}' y2='{y:.1f}' stroke='{GRID}'/>")
        s.append(f"<text x='{l - 6}' y='{y + 4:.1f}' font-size='11' fill='{MUTED}' text-anchor='end'>{v}</text>")
    s.append(f"<text x='{l}' y='{t - 1}' font-size='11' fill='{MUTED}'>{esc(unit)}</text>")
    gw = pw / len(cats)
    n = len(series)
    bw = min(22, (gw - 14) / n - 2)
    for i, c in enumerate(cats):
        x0 = l + i * gw + (gw - n * bw - (n - 1) * 2) / 2
        for j, (_, col, vals) in enumerate(series):
            v = vals[i]
            bh = ph * v / ymax
            x, y = x0 + j * (bw + 2), t + ph - bh
            s.append(f"<path d='M{x:.1f},{t + ph} v{-(bh - 4):.1f} a4,4 0 0 1 4,-4 h{bw - 8:.1f} a4,4 0 0 1 4,4 v{bh - 4:.1f} z' fill='{col}'/>")
        s.append(f"<text x='{l + i * gw + gw / 2:.1f}' y='{t + ph + 16}' font-size='11' fill='{INK2}' text-anchor='middle'>{esc(c)}</text>")
    s.append(f"<line x1='{l}' y1='{t + ph}' x2='{w - r}' y2='{t + ph}' stroke='{MUTED}'/>")
    lx = l
    for name, col, _ in series:
        s.append(f"<rect x='{lx}' y='{h - 18}' width='12' height='12' rx='3' fill='{col}'/>"
                 f"<text x='{lx + 18}' y='{h - 8}' font-size='12' fill='{INK}'>{esc(name)}</text>")
        lx += 30 + 7 * len(name)
    s.append("</svg>")
    return "".join(s)


def lines(series, xlabels, ymin, ymax, ystep, unit, w=640, h=250, hline=None, xtitle="", label_last=True, markers=True):
    """series: (name, color, ys); xlabels: list of str (categorical) or int count (numeric index)"""
    l, r, t, b = 44, 120, 14, (66 if xtitle else 50)
    pw, ph = w - l - r, h - t - b
    nx = xlabels if isinstance(xlabels, int) else len(xlabels)
    pad = 0 if isinstance(xlabels, int) else 30
    X = lambda i: l + pad + ((pw - 2 * pad) * i / (nx - 1) if nx > 1 else pw / 2)
    Y = lambda v: t + ph * (1 - (v - ymin) / (ymax - ymin))
    s = [f"<svg viewBox='0 0 {w} {h}' width='100%' {FONT} role='img'>"]
    v = ymin
    while v <= ymax + 1e-9:
        s.append(f"<line x1='{l}' y1='{Y(v):.1f}' x2='{l + pw}' y2='{Y(v):.1f}' stroke='{GRID}'/>")
        s.append(f"<text x='{l - 6}' y='{Y(v) + 4:.1f}' font-size='11' fill='{MUTED}' text-anchor='end'>{v:g}</text>")
        v += ystep
    s.append(f"<text x='{l}' y='{t - 3}' font-size='11' fill='{MUTED}'>{esc(unit)}</text>")
    if isinstance(xlabels, int):
        for n in [1] + list(range(25, nx + 1, 25)):
            s.append(f"<text x='{X(n - 1):.1f}' y='{t + ph + 16}' font-size='11' fill='{MUTED}' text-anchor='middle'>{n}</text>")
    else:
        for i, xl in enumerate(xlabels):
            s.append(f"<text x='{X(i):.1f}' y='{t + ph + 16}' font-size='11' fill='{INK2}' text-anchor='middle'>{esc(xl)}</text>")
    if xtitle:
        s.append(f"<text x='{l + pw / 2}' y='{t + ph + 32}' font-size='11' fill='{MUTED}' text-anchor='middle'>{esc(xtitle)}</text>")
    if hline:
        val, txt = hline
        s.append(f"<line x1='{l}' y1='{Y(val):.1f}' x2='{l + pw}' y2='{Y(val):.1f}' stroke='{INK}' stroke-width='1.5' stroke-dasharray='5 4'/>")
        s.append(f"<text x='{l + pw + 6}' y='{Y(val) + 4:.1f}' font-size='11.5' fill='{INK}' font-weight='600'>{esc(txt)}</text>")
    for si, (name, col, ys) in enumerate(series):
        dy = -9 if si == 0 else 17
        pts = " ".join(f"{X(i):.1f},{Y(y):.1f}" for i, y in enumerate(ys) if y is not None)
        s.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2' stroke-linejoin='round'/>")
        if markers:
            for i, y in enumerate(ys):
                s.append(f"<circle cx='{X(i):.1f}' cy='{Y(y):.1f}' r='4.5' fill='{col}' stroke='#fff' stroke-width='2'/>")
                s.append(f"<text x='{X(i):.1f}' y='{Y(y) + dy:.1f}' font-size='11' fill='{INK}' text-anchor='middle'>{y:g}</text>")
        if label_last:
            li = max(i for i, y in enumerate(ys) if y is not None)
            s.append(f"<text x='{X(li) + 10:.1f}' y='{Y(ys[li]) + 4:.1f}' font-size='11.5' fill='{INK}'>{esc(name)}</text>")
    lx = l
    for name, col, _ in series:
        s.append(f"<rect x='{lx}' y='{h - 14}' width='12' height='4' rx='2' fill='{col}'/>"
                 f"<text x='{lx + 18}' y='{h - 8}' font-size='12' fill='{INK}'>{esc(name)}</text>")
        lx += 34 + 6.6 * len(name)
    s.append("</svg>")
    return "".join(s)


# ---------- data (all from review/*.json and the project log) ----------
q16 = json.load(open(os.path.join(REV, "b122_pol_ctx16k.json")))
o16 = json.load(open(os.path.join(REV, "oss_ctx16k.json")))
soak_o = json.load(open(os.path.join(REV, "soak16_oss.json")))
soak_q = json.load(open(os.path.join(REV, "soak150.json")))
race = json.load(open(os.path.join(REV, "cancel_race_oss.json")))["summary"]
corr = json.load(open(os.path.join(REV, "soak_oss200.json")))["summary"]["verify_final"]
PNAMES = ["explain_en", "chat_ru", "code_py", "math", "json_extract", "translate", "creative_ru", "plan"]
PLAB = ["explain", "chat (ru)", "code", "math", "JSON", "translate", "story (ru)", "plan"]
dec = lambda d: [next(r["decode_tok_s"] for r in d["runs"] if r["prompt"] == p) for p in PNAMES]
long_q = next(r for r in q16["runs"] if r["prompt"].startswith("long_"))
long_o = next(r for r in o16["runs"] if r["prompt"].startswith("long_"))

ch_122 = hbar([
    ("Whole model in RAM", "65 GB weights > 32 GB RAM", 0.0, GRAY, "does not fit"),
    ("Naive SSD streaming", "same reads, no engine logic · 4.0 GB", 2.33, GRAY, "2.3 tok/s"),
    ("Our engine · 8 GB budget", "earlier version · 7.95 GiB peak", 4.3, C1, "4.3 tok/s"),
    ("Our engine · 16 GiB budget", "15.8 GiB peak, 16k context", q16["decode_tok_s"]["mean"], C1, f"{q16['decode_tok_s']['mean']} tok/s"),
], "tokens / s", 8, title="Qwen3.5-122B decode speed")

ch_30 = hbar([
    ("Whole model in RAM (mlx-lm)", "~17 GB", 59, GRAY, "56–62 tok/s"),
    ("vLLM-Metal CPU offload", "≈4.5 GB", 2.55, GRAY, "2.5–2.6 tok/s"),
    ("Naive SSD streaming", "1.4 GB", 4.07, GRAY, "4.1 tok/s"),
    ("Our engine · 2 GB", "1.98 GB", 7.5, C1, "7.3–7.7 tok/s"),
    ("Our engine · 4.5 GB", "4.36 GB", 13.3, C1, "13.0–13.6 tok/s"),
], "tokens / s", 60, title="Qwen3-30B-A3B decode speed")

ch_prompts = grouped(PLAB, [("Qwen3.5-122B-A10B", C1, dec(q16)), ("gpt-oss-120b (preliminary)", C2, dec(o16))],
                     12, "decode tokens / s · 256 tokens per prompt · 16 GiB budget")

ch_progress = lines([("16k context", C1, [5.98, 6.13, 6.24]), ("32k context", C2, [5.59, 5.91, 6.20])],
                    ["Iteration 1", "Iteration 2", "Iteration 3"], 5, 6.6, 0.25, "decode tok/s, mean of 8 prompts",
                    h=240, hline=(6.0, "goal 6 tok/s"), label_last=False)

fo = [r["fp_GiB"] for r in soak_o["log"]]
fq = [r["fp_GiB"] for r in soak_q["log"]]
ch_soak = lines([("gpt-oss-120b", C2, fo), ("Qwen3.5-122B", C1, fq)], 150, 13.5, 16.5, 0.5,
                "process footprint after each request, GiB", h=270, hline=(16, "16 GiB budget"),
                xtitle="request # (150 mixed requests, cold start)", markers=False, label_last=False)


# ---------- head-to-head vs TUFF (gpt-oss-120b, identical weights) ----------
import re, statistics as st
def ab(d):
    R = {(e, r): json.load(open(os.path.join(REV, d, f"{e}_r{r}.json"))) for e in ("ours", "tuff") for r in (1, 2, 3)}
    per = {e: [st.mean(next(x["decode_tok_s"] for x in R[(e, r)]["runs"] if x["prompt"] == p) for r in (1, 2, 3)) for p in PNAMES] for e in ("ours", "tuff")}
    mean = {e: round(st.mean(per[e]), 2) for e in per}
    rounds = {e: [R[(e, r)]["summary"]["decode_tok_s"]["mean"] for r in (1, 2, 3)] for e in per}
    gbt = {e: st.mean(x["disk_read_GB"] / x["completion_tokens"] for r in (1, 2, 3) for x in R[(e, r)]["runs"] if x["prompt"] in PNAMES) for e in per}
    ttft = {e: st.mean((x.get("ttft_s") or x.get("prefill_s")) for r in (1, 2, 3) for x in R[(e, r)]["runs"] if x["prompt"] in PNAMES) for e in per}
    sm = {e: [R[(e, r)]["summary"]["system_memory"] for r in (1, 2, 3)] for e in per}
    fp = {e: max(R[(e, r)]["summary"]["footprint_peak_GiB"] for r in (1, 2, 3)) for e in per}
    return dict(per=per, mean=mean, rounds=rounds, gbt=gbt, ttft=ttft, sm=sm, fp=fp)
AB0, AB4, AB8 = ab("ab3_bf16e"), ab("press3_4"), ab("press3_8")
def hog(d, e):
    v = []
    for r in (1, 2, 3):
        v += [int(m) for m in re.findall(r"touch pass (\d+) ms", open(os.path.join(REV, d, f"memhog_{e}_r{r}.log")).read())]
    v.sort(); return round(st.median(v)), v[int(0.95 * (len(v) - 1))]
H4 = {e: hog("press3_4", e) for e in ("ours", "tuff")}
H8 = {e: hog("press3_8", e) for e in ("ours", "tuff")}
rng = lambda xs, k: (min(x[k] for x in xs), max(x[k] for x in xs))
X0 = AB0["mean"]["ours"] / AB0["mean"]["tuff"]
X4 = AB4["mean"]["ours"] / AB4["mean"]["tuff"]
X8 = AB8["mean"]["ours"] / AB8["mean"]["tuff"]
drop = lambda ab, e: 100 * (ab["mean"][e] / AB0["mean"][e] - 1)

ch_ab = grouped(PLAB, [("Our engine", C1, AB0["per"]["ours"]), ("TUFF 10.2.2", C2, AB0["per"]["tuff"])],
                10, "decode tokens / s · gpt-oss-120b, identical weights · mean of 3 rounds")
ch_press = lines([("Our engine", C1, [AB0["mean"]["ours"], AB4["mean"]["ours"], AB8["mean"]["ours"]]),
                  ("TUFF 10.2.2", C2, [AB0["mean"]["tuff"], AB4["mean"]["tuff"], AB8["mean"]["tuff"]])],
                 ["no extra load", "other apps hold 4 GiB", "other apps hold 8 GiB"], 3, 9, 1,
                 "decode tok/s, mean of 8 prompts × 3 rounds", h=250)
ch_hog = hbar([
    ("Other apps · with our engine", "4 GiB load · median", H4["ours"][0], C1, f"{H4['ours'][0]:g} ms"),
    ("Other apps · with TUFF", "4 GiB load · median", H4["tuff"][0], C2, f"{H4['tuff'][0]:g} ms"),
    ("Other apps · with our engine", "4 GiB load · 95th percentile", H4["ours"][1], C1, f"{H4['ours'][1]:g} ms"),
    ("Other apps · with TUFF", "4 GiB load · 95th percentile", H4["tuff"][1], C2, f"{H4['tuff'][1]:g} ms"),
], "ms", 700, title="Neighbour app latency")

HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>120B MoE in 16 GB on a Mac</title>
<style>
@page {{ size: A4; margin: 16mm 16mm 16mm 16mm; }}
:root {{ --ink:{INK}; --ink2:{INK2}; --muted:{MUTED}; --rule:#dddcd6; --accent:{C1}; }}
html {{ background:#fff; }}
body {{ font-family: Inter, -apple-system, "Helvetica Neue", Arial, sans-serif; color:var(--ink); font-size:10.5pt; line-height:1.5; margin:0; }}
h1 {{ font-size:21pt; line-height:1.2; margin:0 0 6px; letter-spacing:-0.01em; }}
.sub {{ color:var(--ink2); font-size:11.5pt; margin:0 0 14px; }}
.meta {{ color:var(--muted); font-size:9pt; border-top:1px solid var(--rule); border-bottom:1px solid var(--rule); padding:6px 0; margin-bottom:16px; }}
h2 {{ font-size:13.5pt; margin:22px 0 6px; break-after:avoid; }}
h3 {{ font-size:11pt; margin:14px 0 4px; break-after:avoid; }}
p {{ margin:0 0 8px; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:12px 0 16px; }}
.kpi {{ border:1px solid var(--rule); border-radius:8px; padding:10px 12px; }}
.kpi b {{ display:block; font-size:18pt; line-height:1.1; }}
.kpi span {{ color:var(--ink2); font-size:8.8pt; }}
figure {{ margin:10px 0 16px; break-inside:avoid; }}
figcaption {{ font-size:9pt; color:var(--ink2); margin-top:4px; }}
figure .t {{ font-weight:600; font-size:10.5pt; margin-bottom:4px; }}
table {{ border-collapse:collapse; width:100%; font-size:9.3pt; margin:6px 0 12px; break-inside:avoid; }}
th, td {{ text-align:left; padding:5px 8px; border-bottom:1px solid var(--rule); vertical-align:top; }}
th {{ color:var(--ink2); font-weight:600; }}
table.speed td:first-child {{ white-space:nowrap; }}
td.n, th.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
.ok {{ font-weight:600; }}
.note {{ background:#f5f4f0; border-radius:8px; padding:10px 12px; font-size:9.5pt; break-inside:avoid; }}
ul {{ margin:0 0 8px 18px; padding:0; }} li {{ margin-bottom:3px; }}
.pb {{ break-before:page; }}
code {{ font-family: Menlo, monospace; font-size:9pt; background:#f2f1ed; padding:0 3px; border-radius:3px; }}
</style></head><body>

<h1>Running 120B-class MoE models in 16 GB on a 32 GB MacBook — bit-exact</h1>
<p class="sub"><b>Faster inference. Predictable memory. Less interference with other applications.</b><br>gpt-oss-120b and Qwen3.5-122B-A10B on an M1 Max laptop, inside a hard 16 GiB cap, with every answer identical to the stock implementation — and a head-to-head against an existing open-source engine on byte-identical weights.</p>
<div class="meta">MacBook Pro M1 Max, 32 GB unified memory, internal SSD · macOS 27.2 · MLX 0.32.4 / mlx-lm · measurements 7–9 Nov 2026 · code and benchmark versions frozen with SHA-256 manifest</div>

<div class="kpis">
 <div class="kpi"><b>×{X0:.2f}</b><span>faster decode than TUFF<br>same weights, 3 rounds</span></div>
 <div class="kpi"><b>×{X4:.2f}</b><span>faster when other apps<br>hold 4 GiB of RAM</span></div>
 <div class="kpi"><b>{H4['ours'][0]:g} vs {H4['tuff'][0]:g} ms</b><span>other apps' latency<br>(median, 4 GiB load)</span></div>
 <div class="kpi"><b>9 / 9</b><span>full answers bit-identical<br>to stock mlx-lm, both models</span></div>
</div>

<h2>What this is</h2>
<p>Mixture-of-experts models are big on disk but use only a small part of their weights per token. Qwen3.5-122B-A10B is 65 GB in 4-bit; gpt-oss-120b is 59 GB in MXFP4. Neither fits into a 32 GB Mac, and the usual answer — let the OS page weights in from disk — is slow and makes memory use unpredictable.</p>
<p>We built an inference engine for Apple Silicon that runs such models inside a fixed memory budget you choose (here 16 GiB, half of the machine), keeps the rest of the computer usable, and serves an OpenAI-compatible API. The part of the model that does not fit stays on the internal SSD. <b>Output is lossless:</b> the same weights, the model's own router decides every expert, no distillation, no pruning, no extra quantization. This note reports the numbers and how we checked them; it does not describe the engine internals.</p>

<h2>Speed</h2>
<figure><div class="t">Qwen3.5-122B-A10B (4-bit) on a 32 GB M1 Max</div>{ch_122}
<figcaption>Decode speed, greedy, 256 tokens. 16 GiB result: mean of 8 different prompts (range {q16['decode_tok_s']['min']:.2f}–{q16['decode_tok_s']['max']:.2f}, σ {q16['decode_tok_s']['stdev']}). “Naive streaming” loads each needed expert from the SSD with the same fast reads but without any of the engine's logic.</figcaption></figure>

<figure><div class="t">Smaller model where a full-RAM baseline exists: Qwen3-30B-A3B (4-bit)</div>{ch_30}
<figcaption>128 tokens, 2 prompts. At about the same memory as vLLM-Metal's offload mode the engine is ≈5× faster. With the model fully in RAM it is of course much faster — the point is running models that do not fit.</figcaption></figure>

<figure><div class="t">Speed by prompt type, 16 GiB budget</div>{ch_prompts}
<figcaption>Content changes which experts are needed, so speed varies by prompt: creative text is fastest, structured output (JSON, math) slowest. gpt-oss-120b uses 4 experts per token vs. 8 for Qwen and is faster; its numbers are preliminary (see Caveats).</figcaption></figure>

<table class="speed">
<tr><th>16 GiB budget</th><th class="n">Decode, short</th><th class="n">Long prompt</th><th class="n">Decode, long</th><th class="n">Prefill, long</th><th class="n">Peak</th></tr>
<tr><td>Qwen3.5-122B, ctx ≤ 16k</td><td class="n">6.24 (5.62–7.24)</td><td class="n">{long_q['prompt_tokens']:,} tok</td><td class="n">{long_q['decode_tok_s']:.2f}</td><td class="n">{long_q['prefill_tok_s']:.0f} tok/s</td><td class="n">15.80 GiB</td></tr>
<tr><td>Qwen3.5-122B, ctx ≤ 32k</td><td class="n">6.20 (5.32–7.60)</td><td class="n">30,071 tok</td><td class="n">4.48</td><td class="n">50 tok/s</td><td class="n">15.85 GiB</td></tr>
<tr><td>gpt-oss-120b, ctx ≤ 16k</td><td class="n">8.61 (6.98–10.58)</td><td class="n">{long_o['prompt_tokens']:,} tok</td><td class="n">{long_o['decode_tok_s']:.2f}</td><td class="n">{long_o['prefill_tok_s']:.0f} tok/s</td><td class="n">15.59 GiB</td></tr>
<tr><td>gpt-oss-120b, ctx ≤ 32k</td><td class="n">8.47 (7.00–10.46)</td><td class="n">30,102 tok</td><td class="n">6.13</td><td class="n">73 tok/s</td><td class="n">15.37 GiB</td></tr>
</table>

<figure><div class="t">Getting to the 6 tok/s goal on the 122B model, same 16 GiB budget</div>{ch_progress}
<figcaption>Three engine iterations over two days, measured with the same benchmark (8 prompts × 256 tokens + one long prompt), bit-exact at every step.</figcaption></figure>

<h2>Head-to-head: same model, same weights, same Mac</h2>
<p>We compared against <b>TUFF 10.2.2</b> (open source, <code>github.com/tuff-app/TUFF</code>), a Mac app that also keeps MoE experts on the SSD behind a fixed-size cache. Model: <b>gpt-oss-120b</b>. To rule out a weights advantage we first made the checkpoints identical: expert tensors are the original MXFP4 in both (sampled 144 experts, byte-identical), and we replaced our 8-bit non-expert weights with OpenAI's original bf16 ones — all 471 tensors byte-identical to the file TUFF loads. With 8-bit non-expert weights our engine looked ×1.7 faster; about half of that came from the lighter weights, so everything below is bf16 vs bf16.</p>
<ul>
<li><b>Same workload:</b> warm-up + 8 prompts × 256 tokens, greedy, reasoning “medium”. TUFF via its CLI with explicit settings (16 expert-cache slots per layer — its own estimate of the most that fits in 16 GiB — prefill on, 16k context); its <code>serve</code> mode refused this model on a 32 GB machine. Our engine via its API server, 16 GiB budget, 16k context.</li>
<li><b>3 rounds, alternating order</b> (ours→TUFF, TUFF→ours, ours→TUFF). Before every run all model files of both engines are evicted from the OS cache (verified 0.0 GB), 60 s cool-down, 10 s idle baseline of system memory.</li>
<li><b>Measured outside both engines:</b> process footprint from the kernel, disk reads from <code>iostat</code>, model-file residency via <code>mincore</code>, and system-wide memory from <code>vm_stat</code> (used, file cache, compressed, swap, pressure level) every second.</li>
</ul>
<figure><div class="t">Decode speed by prompt, identical weights, no extra load</div>{ch_ab}
<figcaption>Mean of 3 rounds. Our engine {AB0['mean']['ours']} tok/s (rounds {AB0['rounds']['ours'][0]} / {AB0['rounds']['ours'][1]} / {AB0['rounds']['ours'][2]}), TUFF {AB0['mean']['tuff']} tok/s ({AB0['rounds']['tuff'][0]} / {AB0['rounds']['tuff'][1]} / {AB0['rounds']['tuff'][2]}): ×{X0:.2f}, faster on every prompt in every round. Time to first token {AB0['ttft']['ours']:.1f} s vs {AB0['ttft']['tuff']:.1f} s; SSD reads per generated token {AB0['gbt']['ours']:.2f} vs {AB0['gbt']['tuff']:.2f} GB.</figcaption></figure>

<h3>Where the memory actually goes</h3>
<p>Activity Monitor makes TUFF look twice as lean ({AB0['fp']['tuff']:.1f} vs {AB0['fp']['ours']:.1f} GiB process footprint). System-wide, both take about the same amount of free memory — TUFF's experts live in the macOS file cache, which then forces the system to compress other memory:</p>
<table>
<tr><th>Change vs idle, during the run (3 rounds)</th><th class="n">Our engine</th><th class="n">TUFF 10.2.2</th></tr>
<tr><td>Process footprint (peak)</td><td class="n">{AB0['fp']['ours']:.2f} GiB</td><td class="n">{AB0['fp']['tuff']:.2f} GiB</td></tr>
<tr><td>File cache growth</td><td class="n">{rng(AB0['sm']['ours'],'d_cache_GiB_max')[0]:.1f} … {rng(AB0['sm']['ours'],'d_cache_GiB_max')[1]:.1f} GiB</td><td class="n">+{rng(AB0['sm']['tuff'],'d_cache_GiB_max')[0]:.1f} … {rng(AB0['sm']['tuff'],'d_cache_GiB_max')[1]:.1f} GiB</td></tr>
<tr><td>Free memory taken in total</td><td class="n">{rng(AB0['sm']['ours'],'d_taken_GiB')[0]:.1f} … {rng(AB0['sm']['ours'],'d_taken_GiB')[1]:.1f} GiB</td><td class="n">{rng(AB0['sm']['tuff'],'d_taken_GiB')[0]:.1f} … {rng(AB0['sm']['tuff'],'d_taken_GiB')[1]:.1f} GiB</td></tr>
<tr><td>Compressed memory, system (idle ≈ 2.4 GiB)</td><td class="n">{rng(AB0['sm']['ours'],'compressor_GiB_max')[0]:.1f} … {rng(AB0['sm']['ours'],'compressor_GiB_max')[1]:.1f} GiB</td><td class="n">{rng(AB0['sm']['tuff'],'compressor_GiB_max')[0]:.1f} … {rng(AB0['sm']['tuff'],'compressor_GiB_max')[1]:.1f} GiB</td></tr>
<tr><td>Swap growth</td><td class="n">0</td><td class="n">0</td></tr>
</table>

<h3>Under memory pressure: other apps in use</h3>
<p>A real laptop runs other things. We repeated the A/B (3 rounds each) while a helper process held 4 or 8 GiB and touched every page of it every 5 s, like busy apps. The time it needs for one pass over its own memory is a direct measure of how much the inference engine slows the rest of the computer.</p>
<figure><div class="t">Decode speed as other apps take memory</div>{ch_press}
<figcaption>Our engine: {AB4['mean']['ours']} tok/s with 4 GiB load ({drop(AB4,'ours'):+.0f}%), {AB8['mean']['ours']} with 8 GiB ({drop(AB8,'ours'):+.0f}%). TUFF: {AB4['mean']['tuff']} ({drop(AB4,'tuff'):+.0f}%) and {AB8['mean']['tuff']} ({drop(AB8,'tuff'):+.0f}%). The gap widens from ×{X0:.2f} to ×{X4:.2f} and ×{X8:.2f}. Rounds within ±2%.</figcaption></figure>
<figure><div class="t">How much the engine slows other apps (4 GiB load)</div>{ch_hog}
<figcaption>With our engine the other app stays responsive: {H4['ours'][0]:g} ms median per pass. With TUFF the system compresses the other app's memory to make room for file cache, and every pass costs {H4['tuff'][0]:g} ms. At 8 GiB the machine is simply out of memory for both: medians are equal ({H8['ours'][0]:g} vs {H8['tuff'][0]:g} ms), the tail is worse with TUFF ({H8['ours'][1]:g} vs {H8['tuff'][1]:g} ms at p95), and only with TUFF did macOS raise its memory-pressure warning. Swap did not grow in any run.</figcaption></figure>

<div class="note"><b>What these numbers do not say.</b> TUFF was run through its CLI (a process per prompt; load time excluded) because its server refused the model on this machine; it adds its own 35-token system prompt, so answer texts were not compared. TUFF is faster at prefilling long prompts (+39% in an earlier single run). Its speed varied between sessions (4.9 → 5.4 → 5.8 tok/s on the same setup, cause unknown); we report the best session. This is one machine and one model.</div>

<h2>Memory: a hard cap, measured by the kernel</h2>
<p>Memory is reported as the process <b>physical footprint</b> from the macOS kernel (<code>proc_pid_rusage</code>, the number Activity Monitor shows) including its lifetime maximum — not RSS, which hides GPU buffers. The budget covers everything: weights kept in RAM, KV cache for the full context limit, and runtime overhead. Requests that would exceed the context limit are rejected up front instead of growing memory.</p>
<figure><div class="t">Footprint over a 150-request soak test against the API server</div>{ch_soak}
<figcaption>Mixed load from a cold start: short and medium chats, long prompts up to ~11k tokens, very large <code>max_tokens</code> stopped early by stop strings, cancelled streams, plain completions. Peak: gpt-oss {soak_o['summary']['peak_GiB']} GiB, Qwen {soak_q['summary']['peak_GiB']} GiB. No growth over time (gpt-oss: {soak_o['summary']['footprint_after_short_GiB']['first_quarter_mean']} → {soak_o['summary']['footprint_after_short_GiB']['last_quarter_mean']} GiB after short requests, first vs. last quarter).</figcaption></figure>

<div class="note"><b>A pitfall worth knowing if you benchmark offloading on macOS.</b> Our own early numbers were too good: about 8 GB of model data was silently sitting in the OS file cache, outside the process footprint. Reads you believe bypass the cache may not. Since then every run checks three things: (1) bytes read as counted by the engine, by the kernel per-process counter and by <code>iostat</code> for the disk — they agree; (2) page-cache residency of all model files via <code>mincore</code> before and after — 0.0 GB; (3) footprint from the kernel. All numbers in this note pass these checks; speeds dropped about 10% when we fixed it.</div>

<h2>Correctness: identical to the stock implementation</h2>
<p>“Lossless” is easy to claim, so we test it the strict way: full generated answers are compared with a <b>reference run of unmodified mlx-lm code on the complete original weight tensors</b>, using the same input tokens and the same prefill/cache schedule. We compare every generated token and a SHA-256 of every logits vector — a single differing bit fails the test.</p>
<table>
<tr><th style="width:52%">Check</th><th style="width:16%">Model</th><th>Result</th></tr>
<tr><td>Full answers vs. stock mlx-lm reference: 4 prompts, a ~1.3k-token prompt, a short prompt after it, a 3-turn dialog with prompt-cache reuse</td><td>Qwen3.5-122B<br>gpt-oss-120b</td><td class="ok">9/9 bit-identical<br>9/9 bit-identical</td></tr>
<tr><td>Same, while forcing the engine to reconfigure its memory before every request</td><td>both</td><td class="ok">9/9 bit-identical</td></tr>
<tr><td>200-request correctness soak with randomized reconfiguration (177 times); MoE layer outputs re-computed by stock code and compared</td><td>gpt-oss-120b</td><td class="ok">{corr['equal']:,}/{corr['checked']:,} decode and {corr['equal_prefill']:,}/{corr['checked_prefill']:,} prefill outputs equal, max |diff| 0.0</td></tr>
<tr><td>Cancel a streaming answer mid-way and immediately send the next request, 100 times</td><td>gpt-oss-120b</td><td class="ok">{100 - race['failed']}/100 identical answers, 0 corrupted data</td></tr>
<tr><td>Greedy repeats of fixed prompts during 150-request soaks</td><td>both</td><td class="ok">all identical</td></tr>
</table>
<p>This testing found two real bugs in our engine, both invisible in normal use: a numerical-path difference that made long prompts differ from stock code in the last bits of the logits, and an off-by-one in prompt-cache reuse. Both are fixed; the tests above are after the fixes. It also produced two false alarms worth sharing: gpt-oss's chat template inserts today's date, so “identical” prompts change at midnight; and reused prompt caches legitimately change the prefill schedule. We now freeze input tokens in the reference files.</p>

<h2>The API</h2>
<p>An OpenAI-compatible HTTP server, so existing clients work unchanged (tested with the official <code>openai</code> Python SDK):</p>
<ul>
<li><code>/v1/chat/completions</code> and <code>/v1/completions</code>, streaming (SSE) and non-streaming, <code>stream_options.include_usage</code></li>
<li><code>max_tokens</code>, <code>temperature</code>, <code>top_p</code>, <code>seed</code>, <code>stop</code>, thinking on/off; prompt cache on by default, <code>cache_prompt:false</code> for from-scratch diagnostics</li>
<li>queueing with back-pressure (429), cancellation when the client disconnects, 400 for over-long context</li>
<li><code>/v1/models</code>, <code>/health</code>, <code>/metrics</code> (live footprint, peak, per-request stats) and a small browser chat</li>
</ul>

<h2>Caveats</h2>
<ul>
<li><b>One machine.</b> M1 Max, 32 GB, its internal SSD. Speed is bounded mostly by SSD throughput; newer Macs with faster SSDs should do better, but we have not measured them.</li>
<li><b>Qwen speed numbers predate the last correctness fixes</b> (the long-prompt fix slows Qwen prefill by about 12%; decode needs re-measuring). gpt-oss numbers in the head-to-head are after all fixes, on bf16 non-expert weights; the earlier table above used 8-bit non-expert weights (mlx-community build), which change the model slightly: top-1 agreement with bf16 96.5%, mean KL 0.009 on 1,843 teacher-forced steps.</li>
<li>Peak headroom under the 16 GiB cap is ~170 MiB for Qwen and ~420 MiB for gpt-oss; we plan to raise the default safety reserve to 512 MiB and re-measure.</li>
<li>Single-user, one request at a time (requests are queued). Batch 1 decode is what we optimized for.</li>
<li>Not yet compared against llama.cpp with mmap on the same 122B model.</li>
<li>Expert offloading for MoE models is not a new idea — see e.g. Eliseev &amp; Mazur, “Fast Inference of Mixture-of-Experts Language Models with Offloading” (2023) and Apple's “LLM in a flash” (2023). Our contribution is an engineering one: strict memory cap, honest measurement, and bit-exactness on current 120B-class models on a laptop.</li>
</ul>

<h2>Reproducibility and contact</h2>
<p>Every number above comes from a benchmark that writes a JSON report: per-prompt decode/prefill speed with min/max/σ, kernel peak footprint, bytes read from three independent counters, page-cache residency before/after, and token + logits-hash comparison against a stored reference. The soak tests (mixed load, cancellation race) produce per-request logs. The head-to-head is a single script (alternating rounds, cache eviction, idle baselines, the memory-pressure helper) that an independent engineer can re-run against any engine with an OpenAI API or a CLI; code, benchmark and result files are frozen with a SHA-256 manifest.</p>
<p><b>Interested in independent testing, collaboration or the technology itself?</b> Contact: <span style='background:#fff3a8'>[NAME · EMAIL · LINK]</span></p>
</body></html>"""

open(os.path.join(HERE, "article.html"), "w").write(HTML)
print("wrote article.html")
