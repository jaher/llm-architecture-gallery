#!/usr/bin/env python3
"""Daily updater for jaher/llm-architecture-gallery (fork of rasbt/LLM-architecture-gallery).

- Fetches Sebastian Raschka's live LLM Architecture Gallery index (llms.txt)
  and per-model fact sheets (.md).
- Keeps only models released within the last 6 months.
- Writes models.yml / models.json in the upstream schema (plus a few
  calculator fields) and generates an architecture diagram SVG per model
  in images/architectures/, in the gallery's visual style (blue title,
  grey outer block, blue inner block, white pills, dotted callouts).
- Upstream quarterly snapshot entries are merged in for rich fields
  (summary, memory_calculator overrides) when the model matches.

Data sources are read as text/markdown only; nothing fetched is executed.
"""
import datetime
import html
import json
import os
import re
import sys
import time
import urllib.request

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLMS_URL = "https://sebastianraschka.com/llm-architecture-gallery/llms.txt"
UPSTREAM_YML = "https://raw.githubusercontent.com/rasbt/LLM-architecture-gallery/main/models.yml"
WINDOW_DAYS = 183  # ~6 months
UA = {"User-Agent": "jaher-llm-architecture-gallery-fork/1.0 (daily sync; contact via github.com/jaher)"}


def fetch(url, cache=False):
    cache_path = None
    if cache:
        import hashlib
        cache_dir = os.path.join(ROOT, ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        ext = ".json" if url.endswith(".json") else ".md"
        cache_path = os.path.join(cache_dir, hashlib.sha256(url.encode()).hexdigest() + ext)
        if os.path.exists(cache_path):
            return open(cache_path).read()
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        txt = r.read().decode("utf-8", "replace")
    if cache_path:
        open(cache_path, "w").write(txt)
    return txt


def slugify(name):
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s


def parse_index(txt):
    pat = re.compile(
        r"^- \[(.+?)\]\((https://sebastianraschka\.com/llm-architecture-gallery/models/[^)]+/)\): "
        r"(.+?), (\d{4}-\d{2}-\d{2}) — (.*?)\. \(\[Markdown\]\((https://[^)]+\.md)\)",
        re.M,
    )
    rows = []
    for name, page, company, date, desc, md in pat.findall(txt):
        rows.append(dict(name=name, page=page, company=company, date=date, desc=desc, md=md))
    return rows


def parse_fact_sheet(txt):
    fields = {}
    for line in txt.splitlines():
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*(.+?)\s*\|$", line.strip())
        if m and m.group(1) not in ("Field", "---"):
            fields[m.group(1).strip()] = m.group(2).strip()
    # summary paragraph: first non-heading, non-quote paragraph
    summary = ""
    for para in re.split(r"\n\s*\n", txt):
        p = para.strip()
        if p and not p.startswith(("#", ">", "|", "-")):
            summary = re.sub(r"\s+", " ", p)
            break
    fields["_summary"] = summary
    fields["_raw"] = txt
    return fields


def clean(v):
    if v is None:
        return None
    v = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", str(v))
    return v.strip()


def params_from_scale(scale, override=None):
    if override:
        return int(override)
    m = re.search(r"([\d.]+)\s*([MBT])\b", scale or "")
    if not m:
        return None
    return int(float(m.group(1)) * {"M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)])


def ngram_from_scale(scale):
    m = re.search(r"([\d.]+)\s*([MBT])\s+n-gram", scale or "")
    if not m:
        return 0
    return int(float(m.group(1)) * {"M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)])


def kv_bytes(label):
    m = re.search(r"([\d.]+)\s*KiB", label or "")
    return float(m.group(1)) * 1024 if m else None


def context_tokens(v):
    txt = str(v or "")
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*([KM])?\b", txt)
    if not m:
        return None
    n = float(m.group(1).replace(",", ""))
    mult = {"K": 1024, "M": 1048576}.get(m.group(2), 1)
    return int(n * mult)


def aa_value(fields, prefix):
    for k, v in fields.items():
        if k.startswith(prefix):
            m = re.search(r"[\d.]+", clean(v) or "")
            return float(m.group()) if m else None
    return None


# ---------------------------------------------------------------- internals
CONFIG_KEYS = {
    "hidden_size": ["hidden_size", "d_model", "model_dim", "hidden_dim"],
    "num_layers": ["num_hidden_layers", "n_layer", "num_layers", "n_layers"],
    "num_attention_heads": ["num_attention_heads", "n_head", "num_heads"],
    "num_kv_heads": ["num_key_value_heads", "num_kv_heads", "n_kv_heads"],
    "head_dim": ["head_dim", "attention_head_dim"],
    "intermediate_size": ["intermediate_size", "ffn_hidden_size"],
    "moe_intermediate_size": ["moe_intermediate_size", "expert_intermediate_size"],
    "num_experts": ["n_routed_experts", "num_experts", "num_local_experts", "num_routed_experts", "n_experts"],
    "experts_per_tok": ["num_experts_per_tok", "top_k_experts", "num_experts_per_token", "experts_per_token"],
    "shared_experts": ["n_shared_experts", "num_shared_experts", "shared_experts"],
    "vocab_size_cfg": ["vocab_size"],
    "max_position_embeddings": ["max_position_embeddings", "max_seq_len", "context_length"],
    "sliding_window": ["sliding_window", "sliding_window_size"],
    "kv_lora_rank": ["kv_lora_rank"],
    "q_lora_rank": ["q_lora_rank"],
    "qk_rope_head_dim": ["qk_rope_head_dim"],
    "qk_nope_head_dim": ["qk_nope_head_dim"],
    "index_topk": ["index_topk", "indexer_topk", "indexer_budget"],
    "index_n_heads": ["index_n_heads", "indexer_n_heads"],
    "linear_num_key_heads": ["linear_num_key_heads"],
    "linear_num_value_heads": ["linear_num_value_heads"],
    "linear_key_head_dim": ["linear_key_head_dim"],
    "linear_value_head_dim": ["linear_value_head_dim"],
    "hc_mult": ["hc_mult", "hc_count"],
    "first_k_dense_replace": ["first_k_dense_replace"],
    "mtp_layers": ["num_nextn_predict_layers", "mtp_num_hidden_layers"],
    "partial_rotary_factor": ["partial_rotary_factor"],
    "rope_theta": ["rope_theta"],
}


def _config_dicts(cfg):
    """Candidate dicts in priority order: text/language sub-configs first,
    then root, then other nested dicts (never vision/quantization)."""
    out, seen = [], set()

    def add(d):
        if isinstance(d, dict) and id(d) not in seen:
            seen.add(id(d))
            out.append(d)

    for key in ("text_config", "language_config", "llm_config", "language_model",
                "decoder_config", "text_decoder_config"):
        add(cfg.get(key))
    add(cfg)

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in ("vision_config", "quantization_config", "vision_tower"):
                    continue
                if isinstance(v, dict):
                    add(v)
                    walk(v)
    walk(cfg)
    return out


def extract_internals(cfg, entry, fact_text):
    """Internals from HF config.json (data only) + fact-sheet text mining.
    Only sourced values are recorded; nothing is invented."""
    inter = {}
    if cfg:
        dicts = _config_dicts(cfg)
        for field, keys in CONFIG_KEYS.items():
            for d in dicts:
                hit = next((d[k] for k in keys if isinstance(d.get(k), (int, float))
                            and not isinstance(d.get(k), bool)), None)
                if hit is not None:
                    inter[field] = hit
                    break
        # norm type
        flat_keys = set()
        for d in dicts:
            flat_keys.update(d.keys())
        if "rms_norm_eps" in flat_keys:
            inter["norm_type"] = "RMSNorm"
        elif "layer_norm_eps" in flat_keys or "layernorm_eps" in flat_keys:
            inter["norm_type"] = "LayerNorm"
        # layer_types counts
        for d in dicts:
            lt = d.get("layer_types")
            if isinstance(lt, list) and lt and all(isinstance(x, str) for x in lt):
                counts = {}
                for x in lt:
                    counts[x] = counts.get(x, 0) + 1
                inter["layer_type_counts"] = counts
                break
        # rope type
        for d in dicts:
            rp = d.get("rope_parameters") or d.get("rope_scaling")
            if isinstance(rp, dict):
                if rp.get("rope_type"):
                    inter["rope_type"] = rp["rope_type"]
                if isinstance(rp.get("partial_rotary_factor"), (int, float)):
                    inter.setdefault("partial_rotary_factor", rp["partial_rotary_factor"])
                if inter.get("rope_type"):
                    break
        if cfg.get("model_type"):
            inter["model_type"] = cfg["model_type"]
        inter["config_source"] = "huggingface-config"
    # ---- text mining (fact sheet + summary/highlight/attention/layer_mix)
    text = " ".join(str(entry.get(k) or "") for k in
                    ("summary", "highlight", "attention", "layer_mix", "decoder_type", "scale"))
    full = text + " " + (fact_text or "")
    low = full.lower()
    if "num_experts" not in inter:
        m = re.search(r"(\d+)\s+of\s+(\d+)\s+routed experts", full)
        if m:
            inter["experts_per_tok"] = int(m.group(1))
            inter["num_experts"] = int(m.group(2))
        else:
            m = re.search(r"(\d+)\s+routed experts", full)
            if m:
                inter["num_experts"] = int(m.group(1))
    if "shared_experts" not in inter:
        m = re.search(r"(\d+|one|two)\s+shared experts?", full, re.I)
        if m:
            inter["shared_experts"] = {"one": 1, "two": 2}.get(m.group(1).lower(),
                                                               int(m.group(1)) if m.group(1).isdigit() else None)
    if "num_attention_heads" not in inter:
        m = re.search(r"(\d+)\s+(?:query|Q)\s+heads", full)
        if m:
            inter["num_attention_heads"] = int(m.group(1))
    if "num_kv_heads" not in inter:
        m = re.search(r"(\d+)\s+KV\s+heads", full)
        if m:
            inter["num_kv_heads"] = int(m.group(1))
    if "sliding_window" not in inter or not inter.get("sliding_window"):
        m = re.search(r"sliding[- ]window[^.]{0,40}?([\d,]{3,})\s*tokens", full, re.I)
        if m:
            inter["sliding_window"] = int(m.group(1).replace(",", ""))
    inter["gated_residual"] = bool(re.search(
        r"gated residual|GR Read|GR Write|hyper-?connection|mHC|pre-mix", full))
    if re.search(r"\bmHC\b|pre-mix", full) and not re.search(r"gated residual|GR Read", full, re.I):
        inter["residual_kind"] = "mhc"
    elif inter["gated_residual"]:
        inter["residual_kind"] = "gr"
    if inter["gated_residual"] and "hc_mult" not in inter:
        m = re.search(r"(\d+)\s+(?:parallel\s+)?residual (?:branches|streams)", full)
        inter["hc_mult"] = int(m.group(1)) if m else 4
    inter["qk_norm"] = bool(re.search(r"QK-?Norm|Q/K\s+(?:RMSNorm|L2|Norm)", full))
    if re.search(r"partial RoPE", full, re.I):
        inter["rope_variant"] = "Partial RoPE"
    elif re.search(r"\bNoPE\b", full):
        inter["rope_variant"] = "NoPE"
    elif re.search(r"YaRN", full):
        inter["rope_variant"] = "YaRN RoPE"
    elif re.search(r"\bRoPE\b", full):
        inter["rope_variant"] = "RoPE"
    if inter.get("rope_type") == "yarn" and inter.get("rope_variant") in (None, "RoPE"):
        inter["rope_variant"] = "YaRN RoPE"
    if inter.get("partial_rotary_factor") and inter["partial_rotary_factor"] < 1 \
            and inter.get("rope_variant") in (None, "RoPE"):
        inter["rope_variant"] = "Partial RoPE"
    inter["engram"] = bool(re.search(r"\bEngram\b", full))
    if "norm_type" not in inter and re.search(r"RMSNorm", full):
        inter["norm_type"] = "RMSNorm"
    return {k: v for k, v in inter.items() if v is not None}


def fetch_config(fact_text):
    """HF config.json linked from the fact sheet, cached. Data only."""
    m = re.search(r"Model configuration[^\]]*\]\((https://huggingface\.co/[^)]+)\)", fact_text or "")
    if not m:
        return None, None
    url = m.group(1).replace("/blob/", "/raw/")
    try:
        txt = fetch(url, cache=True)
        return json.loads(txt), url
    except Exception as e:
        print(f"    config fetch failed ({url}): {e}")
        return None, url


# ---------------------------------------------------------------- SVG diagram v2
BLUE = "#1e90e8"
INNER = "#6ea3cf"
OUTER = "#d9d9d9"
DARK = "#4d4d4d"
PINK = "#f2a49b"
CELL_BLUE = "#b9cfe6"
CELL_ORANGE = "#f6c79b"
GREY_PILL = "#e3e3e3"
FONT = "Helvetica, Arial, sans-serif"


def esc(s):
    return html.escape(str(s), quote=True)


def wrap(text, width):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def arrow(x1, y1, x2, y2, w=3):
    """Straight connector with a filled arrowhead at (x2,y2)."""
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    L, spread = 15, 0.42
    p1 = (x2 - L * math.cos(ang - spread), y2 - L * math.sin(ang - spread))
    p2 = (x2 - L * math.cos(ang + spread), y2 - L * math.sin(ang + spread))
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="black" stroke-width="{w}"/>'
            f'<path d="M {x2} {y2} L {p1[0]:.1f} {p1[1]:.1f} L {p2[0]:.1f} {p2[1]:.1f} Z" fill="black"/>')


def varrow(x, y_bottom, y_top):
    return arrow(x, y_bottom, x, y_top)


def pill(x, y, w, label, sub=None, fill="white", size=25, bold=False, blue_label=False, h=None):
    h = h or (66 if sub else 54)
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="15" fill="{fill}" stroke="black" stroke-width="2.5"/>']
    ty = y + (30 if sub else h // 2 + 9)
    weight = ' font-weight="bold"' if bold else ""
    color = BLUE if blue_label else "black"
    out.append(f'<text x="{x + w/2}" y="{ty}" text-anchor="middle" font-size="{size}" fill="{color}"{weight}>{esc(label)}</text>')
    if sub:
        out.append(f'<text x="{x + w/2}" y="{y + 56}" text-anchor="middle" font-size="19" fill="black">{esc(sub)}</text>')
    return "\n".join(out), h


def callout(x, y, lines, tx, ty):
    """Left annotation; lines = list of segment lists [(text, is_blue), ...]."""
    longest = max((sum(len(t) for t, _ in ln) for ln in lines), default=0)
    sx = min(x + 392, x + longest * 14.5 + 16)
    out = [f'<line x1="{sx}" y1="{y - 9}" x2="{tx}" y2="{ty}" stroke="black" stroke-width="3.5" '
           f'stroke-dasharray="0.1 9" stroke-linecap="round"/>']
    for i, segs in enumerate(lines):
        tspans = "".join(
            f'<tspan fill="{BLUE if blue else "black"}">{esc(t)}</tspan>' for t, blue in segs)
        out.append(f'<text x="{x}" y="{y + i * 35}" font-size="28" font-weight="bold">{tspans}</text>')
    return "\n".join(out)


def fmt_int(n):
    return f"{int(n):,}"


def fmt_ctx(n):
    if not n:
        return None
    if n >= 1048576:
        v = n / 1048576
        return f"{v:.0f}M" if v == int(v) else f"{v:.1f}M"
    return f"{round(n/1024)}k"


def layer_components(m):
    mix = m.get("layer_mix") or ""
    comps = []
    for part in re.split(r"[;]", mix):
        for num, name in re.findall(r"(\d+)\s+([A-Za-z][A-Za-z0-9 /&\-]*?)(?=\s*\+|\s*$|\s*\(|,)", part):
            name = name.strip(" +")
            if name and not re.search(r"dense|MoE|FFN|MTP|layer", name, re.I):
                comps.append((int(num), name))
    return comps


def attention_title(m):
    """Short mechanism name(s) for the dark box, from layer_mix/attention."""
    comps = layer_components(m)
    attn = m.get("attention") or ""
    expand = {"QSA": "Qwen Sparse Attention (QSA)", "DSA": "DeepSeek Sparse Attention (DSA)",
              "MSA2": "MiniMax Sparse Attention 2", "MSA": "MiniMax Sparse Attention",
              "CSA2": "Compressed Sparse Attention 2", "GQA": "Grouped-query attention",
              "MLA": "Multi-head latent attention", "KDA": "Kimi Delta Attention",
              "SWA": "Sliding-window attention", "HCA": "Hybrid compressed attention",
              "LSA": "LongCat Sparse Attention", "GDLA": "Gated delta latent attention"}
    known = [("Compressed Sparse Attention", "Compressed Sparse Attention 2 (CSA2)"),
             ("Qwen Sparse Attention", "Qwen Sparse Attention (QSA)"),
             ("DeepSeek Sparse Attention", "DeepSeek Sparse Attention (DSA)"),
             ("MiniMax Sparse Attention", "MiniMax Sparse Attention"),
             ("Multi-head latent attention", "Multi-head latent attention"),
             ("CSA2", "Compressed Sparse Attention 2 (CSA2)"),
             ("QSA", "Qwen Sparse Attention (QSA)"),
             ("MSA2", "MiniMax Sparse Attention 2"), ("MSA", "MiniMax Sparse Attention"),
             ("DSA", "DeepSeek Sparse Attention (DSA)"), ("LSA", "LongCat Sparse Attention"),
             ("HCA", "Hybrid compressed attention"),
             ("Gated DeltaNet", "Gated DeltaNet"), ("Kimi Delta Attention", "Kimi Delta Attention"),
             ("KDA", "Kimi Delta Attention"), ("DeltaNet", "DeltaNet"),
             ("MLA", "Multi-head latent attention"), ("Mamba-2", "Mamba-2"),
             ("Mamba-3", "Mamba-3"), ("ShortConv", "ShortConv"),
             ("DiffTPA", "Differential tensor-product attention"),
             ("GDLA", "Gated delta latent attention"),
             ("sliding-window", "Sliding-window attention"), ("SWA", "Sliding-window attention"),
             ("GQA", "Grouped-query attention")]
    found, matched_tokens = [], []
    for token, label in known:
        if any(token.lower() in t.lower() and token.lower() != t.lower() for t in matched_tokens):
            continue
        if any(label.startswith(f) or f.startswith(label) for f in found):
            continue
        if re.search(r"\b" + re.escape(token) + r"\b", attn, re.I) and label not in found:
            found.append(label)
            matched_tokens.append(token)
    # hybrid: first two distinct mechanisms mentioned in layer_mix order of appearance
    mix_text = m.get("layer_mix") or ""
    found.sort(key=lambda lb: min([attn.lower().find(t.lower()) for t, l in known if l == lb
                                   and attn.lower().find(t.lower()) >= 0] or [999]))
    if len(found) >= 2:
        ratio = None
        rm = re.search(r"(\d+)\s*:\s*(\d+)", attn)
        if not rm:
            mix_text = m.get("layer_mix") or ""
            found.sort(key=lambda lb: min([mix_text.lower().find(t.lower()) for t, l in known if l == lb
                                           and mix_text.lower().find(t.lower()) >= 0] or [999]))
        if rm:
            ratio = f"in {rm.group(1)}:{rm.group(2)} ratio"
        elif len(comps) >= 2:
            import math
            a, b = comps[0][0], comps[1][0]
            g = math.gcd(a, b)
            ratio = f"in {a//g}:{b//g} ratio" if g else None
        return found[:2], ratio
    if len(found) == 1 and not comps:
        return found, None
    names = []
    for _, name in comps[:2]:
        key = name.split()[-1].strip("()")
        names.append(expand.get(name, expand.get(key, name)))
    if len(names) >= 2:
        ratio = f"{comps[0][0]}:{comps[1][0]}"
        # reduce ratio
        import math
        g = math.gcd(comps[0][0], comps[1][0])
        if g > 1:
            ratio = f"{comps[0][0]//g}:{comps[1][0]//g}"
        return names, f"in {ratio} ratio"
    if names:
        return names, None
    first = re.split(r"[.;]", attn)[0]
    first = re.sub(r"\s+with\s+.*$", "", first)
    return [first or "Attention"], None


def inset_family(m):
    text = " ".join(str(m.get(k) or "") for k in ("attention", "layer_mix", "decoder_type"))
    inter = m.get("internals") or {}
    if re.search(r"QSA|DSA|MSA|CSA|Sparse Attention|sparse indexer|IndexCache|IndexPool|LSA|HCA|DiffTPA", text):
        return "sparse"
    if re.search(r"\bMLA\b|latent attention", text) or inter.get("kv_lora_rank"):
        return "mla"
    if re.search(r"sliding", text, re.I):
        return "sliding"
    if re.search(r"DeltaNet|Delta Attention|KDA|Mamba|ShortConv|linear attention|recurrent", text, re.I):
        return "linear"
    return "gqa"


# ---- inset graphics -------------------------------------------------------
def matrix_inset(x, y, w, title, mode, caption):
    """Causal attention matrix, Raschka-style: blue=attend, orange=masked."""
    out = [f'<text x="{x + w/2}" y="{y + 52}" text-anchor="middle" font-size="34" font-weight="bold">{esc(title)}</text>']
    words = "The model learns to attend selectively to blocks of past context tokens".split()
    n = 12
    cell, gap = 40, 5
    grid_w = n * (cell + gap)
    gx = x + (w - grid_w) // 2 + 52
    gy = y + 205
    if mode == "sparse":
        for b in range(3):
            out.append(f'<text x="{gx + b * 4 * (cell + gap) + 2 * cell}" y="{y + 92}" text-anchor="middle" '
                       f'font-size="21" fill="#777">Block {b + 1}</text>')
    for j, word in enumerate(words):
        cxp = gx + j * (cell + gap) + cell // 2
        out.append(f'<text x="{cxp}" y="{gy - 14}" font-size="20" text-anchor="start" '
                   f'transform="rotate(-90 {cxp} {gy - 14})">{esc(word)}</text>')
    for i, word in enumerate(words):
        out.append(f'<text x="{gx - 14}" y="{gy + i * (cell + gap) + cell // 2 + 7}" '
                   f'text-anchor="end" font-size="20">{esc(word)}</text>')
        for j in range(n):
            if mode == "sparse":
                # selected complete blocks (block 0 for late rows) + causal in own block
                attend = (j // 4 == i // 4 and j <= i) or (i >= 8 and j < 4)
            elif mode == "sliding":
                attend = 0 <= i - j <= 3
            else:  # causal
                attend = j <= i
            fill = CELL_BLUE if attend else CELL_ORANGE
            cxp, cyp = gx + j * (cell + gap), gy + i * (cell + gap)
            out.append(f'<rect x="{cxp}" y="{cyp}" width="{cell}" height="{cell}" rx="7" fill="{fill}"/>')
            out.append(f'<text x="{cxp + cell/2}" y="{cyp + cell/2 + 7}" text-anchor="middle" font-size="20">'
                       f'{"1" if attend else "0"}</text>')
    if mode == "sparse":
        # highlight row "context": selected block + own block, curved arrow like reference
        ry = gy + 10 * (cell + gap)
        for bx0 in (gx - 5, gx + 8 * (cell + gap) - 5):
            out.append(f'<rect x="{bx0}" y="{ry - 5}" width="{4 * cell + 3 * gap + 10}" height="{cell + 10}" '
                       f'rx="16" fill="none" stroke="{BLUE}" stroke-width="5"/>')
        ax1, ax2 = gx + 2 * (cell + gap), gx + 9 * (cell + gap)
        out.append(f'<path d="M {ax1} {ry - 8} Q {(ax1 + ax2)/2} {ry - 120} {ax2} {ry - 14}" fill="none" '
                   f'stroke="{BLUE}" stroke-width="5"/>')
        out.append(f'<path d="M {ax2} {ry - 8} l -20 -4 l 8 18 Z" fill="{BLUE}"/>')
    cy = gy + n * (cell + gap) + 44
    for line in wrap(caption, 58)[:3]:
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="23">{esc(line)}</text>')
        cy += 32
    return "\n".join(out), cy - y


def mla_inset(x, y, w, m):
    inter = m.get("internals") or {}
    out = [f'<text x="{x + w/2}" y="{y + 52}" text-anchor="middle" font-size="34" font-weight="bold">'
           f'Multi-head latent attention</text>']
    cx = x + w // 2
    hidden = inter.get("hidden_size")
    rank = inter.get("kv_lora_rank")
    boxes = [
        (f"hidden state h" + (f"  ({fmt_int(hidden)})" if hidden else ""), "white"),
        ("down-projection  W^DKV", GREY_PILL),
        (f"latent  c_KV" + (f"  (rank {fmt_int(rank)})" if rank else "") + "  ← cached", "#cfe3f5"),
        ("up-projection  W^UK / W^UV", GREY_PILL),
        ("keys K  ·  values V  (all heads)", "white"),
    ]
    by = y + 110
    for label, fill in boxes:
        p, h = pill(cx - 300, by, 600, label, fill=fill, size=25)
        out.append(p)
        if label != boxes[-1][0]:
            out.append(varrow(cx, by + h + 46, by + h + 4) if False else arrow(cx, by + h, cx, by + h + 46))
        by += h + 46
    cap = ("Keys and values are compressed into a low-rank latent vector; "
           "the KV cache stores the latent, not per-head K/V.")
    cy = by + 26
    for line in wrap(cap, 58)[:3]:
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="23">{esc(line)}</text>')
        cy += 32
    return "\n".join(out), cy - y


def linear_inset(x, y, w, m, title):
    inter = m.get("internals") or {}
    out = [f'<text x="{x + w/2}" y="{y + 52}" text-anchor="middle" font-size="34" font-weight="bold">{esc(title)}</text>']
    cx = x + w // 2
    # recurrence: S_{t-1} -> gate/decay -> S_t, q_t reads out
    by = y + 240
    p, h = pill(x + 60, by, 210, "state  S(t−1)", fill="#cfe3f5", size=24); out.append(p)
    upd = "selective state update" if "Mamba" in title else "gated delta update"
    p, h = pill(cx - 150, by, 300, upd, fill=GREY_PILL, size=23); out.append(p)
    p, h = pill(x + w - 270, by, 210, "state  S(t)", fill="#cfe3f5", size=24); out.append(p)
    out.append(arrow(x + 270, by + 27, cx - 154, by + 27))
    out.append(arrow(cx + 150, by + 27, x + w - 274, by + 27))
    # k/v write in from below, q read out above
    p, h = pill(cx - 190, by + 190, 380, "key k(t) · value v(t)  write", size=23); out.append(p)
    out.append(arrow(cx, by + 190, cx, by + 58))
    p, h = pill(cx - 190, by - 120, 380, "query q(t)  →  output o(t)", size=23); out.append(p)
    out.append(arrow(cx + 90, by, cx + 90, by - 62))
    facts = []
    if inter.get("linear_num_key_heads"):
        facts.append(f"{inter['linear_num_key_heads']} QK heads"
                     + (f" · {inter['linear_num_value_heads']} V heads" if inter.get("linear_num_value_heads") else ""))
    cap = ("A fixed-size recurrent state replaces the growing KV cache: each token "
           "writes into the state and reads with its query.")
    cy = by + 320
    for line in wrap(cap, 58)[:3]:
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="23">{esc(line)}</text>')
        cy += 32
    if facts:
        out.append(f'<text x="{x + w/2}" y="{cy + 8}" text-anchor="middle" font-size="24" font-weight="bold">'
                   f'<tspan fill="{BLUE}">{esc(facts[0].split(" ")[0])}</tspan>'
                   f'<tspan>{esc(facts[0][len(facts[0].split(" ")[0]):])}</tspan></text>')
        cy += 44
    return "\n".join(out), cy - y


def gqa_inset(x, y, w, m):
    inter = m.get("internals") or {}
    q, kv = inter.get("num_attention_heads"), inter.get("num_kv_heads")
    title = "Grouped-query attention" if kv and q and kv < q else "Multi-head attention"
    svg, used = matrix_inset(x, y, w, title, "causal",
                             "Each token attends to itself and all earlier tokens (causal mask).")
    out = [svg]
    cy = y + used + 16
    if q and kv:
        group = q // kv if kv and q % kv == 0 else None
        txt = f"{q} query heads share {kv} KV heads" + (f"  ({group} Q per KV head)" if group else "")
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="25" font-weight="bold">'
                   f'<tspan fill="{BLUE}">{q}</tspan><tspan>{esc(txt[len(str(q)):])}</tspan></text>')
        cy += 40
    return "\n".join(out), cy - y


def moe_inset(x, y, w, m):
    inter = m.get("internals") or {}
    n_exp, topk, shared = inter.get("num_experts"), inter.get("experts_per_tok"), inter.get("shared_experts")
    out = [f'<text x="{x + w/2}" y="{y + 48}" text-anchor="middle" font-size="32" font-weight="bold">MoE layer</text>']
    cx = x + w // 2
    # sum circle at top
    sy = y + 132
    out.append(f'<circle cx="{cx}" cy="{sy}" r="30" fill="white" stroke="black" stroke-width="3"/>'
               f'<text x="{cx}" y="{sy + 12}" text-anchor="middle" font-size="38">+</text>')
    out.append(arrow(cx, sy - 30, cx, sy - 66))
    # expert boxes
    ey = y + 192
    labels = [("Feed forward", "1", "black"), ("Feed forward", fmt_int(n_exp) if n_exp else "N", BLUE)]
    if shared:
        labels.append((f"{shared} shared expert" + ("s" if shared > 1 else ""), None, None))
    bw = 225
    total_w = len(labels) * bw + (len(labels) - 1) * 70
    ex = cx - total_w // 2
    centers = []
    for label, badge, badge_color in labels:
        p, h = pill(ex, ey, bw, label, fill=GREY_PILL, size=22)
        out.append(p)
        centers.append(ex + bw // 2)
        if badge:
            out.append(f'<rect x="{ex + bw/2 - 34}" y="{ey + h + 4}" width="68" height="40" rx="8" fill="{badge_color}"/>'
                       f'<text x="{ex + bw/2}" y="{ey + h + 32}" text-anchor="middle" font-size="22" '
                       f'font-weight="bold" fill="white">{esc(badge)}</text>')
        out.append(arrow(ex + bw // 2, ey, cx, sy + 34))
        ex += bw + 70
    if len(labels) >= 2:
        out.append(f'<text x="{(centers[0] + centers[1])//2}" y="{ey + 38}" text-anchor="middle" '
                   f'font-size="30" font-weight="bold">···</text>')
    # router
    ry = ey + 132
    out.append(f'<rect x="{cx - 110}" y="{ry}" width="220" height="56" rx="15" fill="white" '
               f'stroke="{BLUE}" stroke-width="4"/>'
               f'<text x="{cx}" y="{ry + 37}" text-anchor="middle" font-size="26" fill="{BLUE}">Router</text>')
    for c in centers:
        out.append(arrow(cx, ry, c, ey + 58))
    out.append(arrow(cx, ry + 120, cx, ry + 60))
    cap_bits = []
    if n_exp and topk:
        cap_bits.append(f"top-{topk} of {fmt_int(n_exp)} routed experts per token")
    if shared:
        cap_bits.append(f"+ {shared} shared")
    cy = ry + 152
    if cap_bits:
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="24" font-weight="bold">'
                   f'{esc(" ".join(cap_bits))}</text>')
        cy += 36
    return "\n".join(out), cy - y


def gr_inset(x, y, w, m):
    inter = m.get("internals") or {}
    branches = inter.get("hc_mult") or 4
    mhc = inter.get("residual_kind") == "mhc"
    title = "Single-Pass mHC" if mhc else "GR (Gated Residual)"
    out = [f'<text x="{x + w/2}" y="{y + 52}" text-anchor="middle" font-size="34" font-weight="bold">'
           f'<tspan fill="{BLUE}">{esc(title.split(" ")[0])}</tspan>'
           f'<tspan>{esc(title[len(title.split(" ")[0]):])}</tspan></text>']
    by = y + 105
    # three boxes with branch lines
    boxes = ([("Previous pre-mix", ["(4 to 1)"]), ("RMSNorm + sublayer", ["(attention or MoE)"]),
              ("mHC post", ["+ residual"])] if mhc else
             [("GR Read", ["RMSNorm each branch", "element-wise gates", "gated average"]),
              ("Sublayer", ["(attention or MoE)"]),
              ("GR Write", ["one scalar gate", "for each branch"])])
    bw = 212
    total_w = 3 * bw + 2 * 58
    bx = x + (w - total_w) // 2
    centers = []
    for title, subs in boxes:
        fill = GREY_PILL if title == "Sublayer" else "white"
        out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="150" rx="16" fill="{fill}" '
                   f'stroke="black" stroke-width="2.5"/>')
        out.append(f'<text x="{bx + bw/2}" y="{by + 42}" text-anchor="middle" font-size="{22 if len(title) > 12 else 26}" '
                   f'font-weight="bold" fill="{BLUE if title not in ("Sublayer", "RMSNorm + sublayer") else "black"}">{esc(title)}</text>')
        for i, s in enumerate(subs):
            out.append(f'<text x="{bx + bw/2}" y="{by + 78 + i * 30}" text-anchor="middle" font-size="20">{esc(s)}</text>')
        centers.append((bx, bx + bw))
        bx += bw + 58
    out.append(arrow(centers[0][1], by + 75, centers[1][0] - 4, by + 75))
    out.append(arrow(centers[1][1], by + 75, centers[2][0] - 4, by + 75))
    for i in range(4):
        ly = by + 28 + i * 32
        out.append(f'<line x1="{centers[0][0] - 46}" y1="{ly}" x2="{centers[0][0]}" y2="{ly}" stroke="black" stroke-width="2.5"/>'
                   f'<circle cx="{centers[0][0] - 50}" cy="{ly}" r="6" fill="black"/>')
        out.append(f'<line x1="{centers[2][1]}" y1="{ly}" x2="{centers[2][1] + 46}" y2="{ly}" stroke="black" stroke-width="2.5"/>'
                   f'<circle cx="{centers[2][1] + 50}" cy="{ly}" r="6" fill="black"/>')
    cy = by + 205
    out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="27" font-weight="bold">'
               f'with <tspan fill="{BLUE}">{branches}</tspan> parallel residual {"streams" if mhc else "branches"}</text>')
    cy += 42
    for line in (("Each sublayer computes pre-mix weights", "for the next sublayer.") if mhc else
                 ("GR Read collapses the branches to one sublayer input;",
                  "GR Write injects the output into all branches.")):
        out.append(f'<text x="{x + w/2}" y="{cy}" text-anchor="middle" font-size="23">{esc(line)}</text>')
        cy += 33
    return "\n".join(out), cy - y


def facts_block(x, y, w, m, max_y=None):
    """Layer mix / decoder / highlight text under the main inset graphic."""
    out = []
    cy = y
    for heading, body in (("Layer mix", m.get("layer_mix")), ("Highlight", m.get("highlight") or m.get("summary"))):
        if not body:
            continue
        out.append(f'<text x="{x + 36}" y="{cy}" font-size="27" font-weight="bold">{esc(heading)}</text>')
        cy += 38
        for line in wrap(body, 62)[:4]:
            if max_y and cy > max_y:
                break
            out.append(f'<text x="{x + 36}" y="{cy}" font-size="23">{esc(line)}</text>')
            cy += 32
        cy += 18
    return "\n".join(out), cy - y


def diagram_svg(m):
    W, H = 2000, 1650
    inter = m.get("internals") or {}
    cx = 760
    title_lines = wrap(m["name"], 30)[:2]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}">',
             f'<rect width="{W}" height="{H}" fill="white"/>']
    ty = 82
    for line in title_lines:
        parts.append(f'<text x="{cx}" y="{ty}" text-anchor="middle" font-size="66" font-weight="bold" '
                     f'fill="{BLUE}">{esc(line)}</text>')
        ty += 70
    top = ty + 4
    outer_x, outer_w = 430, 660
    outer_top, outer_bot = top + 26, 1445
    inner_x, inner_w = 500, 520
    parts.append(f'<rect x="{outer_x}" y="{outer_top}" width="{outer_w}" height="{outer_bot - outer_top}" '
                 f'rx="48" fill="{OUTER}" stroke="black" stroke-width="2.5"/>')
    # ---- top of stack: linear output, final norm
    norm_name = inter.get("norm_type") or "Norm"
    gr = bool(inter.get("gated_residual"))
    mhc = inter.get("residual_kind") == "mhc"
    final_label = ("Final pre-mix" if mhc else "Final GR Read") if gr else f"Final {norm_name}"
    ly = outer_top + 38
    p, lh = pill(cx - 175, ly, 350, "Linear output layer", size=25); parts.append(p)
    parts.append(arrow(cx, ly, cx, ly - 52))  # out arrow
    fy = ly + lh + 52
    p, fh = pill(cx - 155, fy, 310, final_label, size=25, blue_label=gr, bold=gr); parts.append(p)
    parts.append(arrow(cx, fy, cx, ly + lh + 4))
    inner_top = fy + fh + 42
    inner_bot = 1315
    parts.append(f'<rect x="{inner_x}" y="{inner_top}" width="{inner_w}" height="{inner_bot - inner_top}" '
                 f'rx="42" fill="{INNER}"/>')
    # ---- inner stack (bottom-up list of elements)
    is_moe = bool(inter.get("num_experts")) or "moe" in (m.get("decoder_type") or "").lower() \
        or "active" in (m.get("scale") or "")
    ffn_label = "MoE" if is_moe else "Feed-forward"
    attn_names, attn_ratio = attention_title(m)
    attn_lines = []
    for i, name in enumerate(attn_names):
        if i:
            attn_lines.append(("or", False))
        attn_lines += [(ln, True) for ln in wrap(name, 26)]
    if attn_ratio:
        attn_lines.append((attn_ratio, False))
    attn_h = max(120, 44 + 34 * len(attn_lines))
    if gr:
        read_l, write_l = ("mHC pre-mix", "mHC post") if mhc else ("GR Read", "GR Write")
        stack = [("pill", read_l, True), ("attn", None, False), ("pill", write_l, True),
                 ("pill", read_l, True), ("ffn", ffn_label, False), ("pill", write_l, True)]
    else:
        stack = [("pill", norm_name, False), ("attn", None, False), ("add", None, False),
                 ("pill", norm_name, False), ("ffn", ffn_label, False), ("add", None, False)]
    heights = {"pill": 54, "attn": attn_h, "ffn": 60, "add": 44}
    total_h = sum(heights[k] for k, _, _ in stack)
    gap = max(38, (inner_bot - inner_top - 90 - total_h) // (len(stack) - 1))
    # positions top-down
    elems = []
    ey = inner_top + 45
    for kind, label, blue in reversed(stack):
        elems.append((kind, label, blue, ey, heights[kind]))
        ey += heights[kind] + gap
    elems.reverse()  # bottom-up order restored with y coords
    attn_cy = None
    moe_cy = None
    add_centers = []
    gr_centers = []
    for kind, label, blue, ey, eh in elems:
        if kind == "pill":
            p, _ = pill(cx - 135, ey, 270, label, size=25, blue_label=blue, bold=blue)
            parts.append(p)
            if blue:
                gr_centers.append(ey + eh // 2)
        elif kind == "ffn":
            p, _ = pill(cx - 155, ey, 310, label, fill=GREY_PILL, size=26, bold=True)
            parts.append(p)
            moe_cy = ey + eh // 2
        elif kind == "attn":
            parts.append(f'<rect x="{cx - 215}" y="{ey}" width="430" height="{eh}" rx="18" fill="{DARK}" '
                         f'stroke="black" stroke-width="2.5"/>')
            for i, (line, pink) in enumerate(attn_lines):
                parts.append(f'<text x="{cx}" y="{ey + 42 + i * 34}" text-anchor="middle" font-size="25" '
                             f'font-weight="bold" fill="{PINK if pink else "white"}">{esc(line)}</text>')
            attn_cy = ey + eh // 2
        elif kind == "add":
            parts.append(f'<circle cx="{cx}" cy="{ey + eh//2}" r="21" fill="white" stroke="black" stroke-width="2.5"/>'
                         f'<text x="{cx}" y="{ey + eh//2 + 10}" text-anchor="middle" font-size="30">+</text>')
            add_centers.append(ey + eh // 2)
    # vertical flow arrows between consecutive elements (bottom-up)
    for (k1, _, _, y1, h1), (k2, _, _, y2, h2) in zip(elems, elems[1:]):
        parts.append(arrow(cx, y1, cx, y2 + h2 + 4))
    # arrow from inner top element up to final norm
    top_elem = elems[-1]
    parts.append(arrow(cx, inner_top + 6, cx, fy + fh + 4))
    # ---- residual trunk (right side inside inner block)
    trunk_x = inner_x + inner_w - 44
    bot_elem = elems[0]
    trunk_bot = bot_elem[3] + bot_elem[4] + 30
    trunk_top = (gr_centers[-1] if gr else add_centers[-1])
    parts.append(f'<line x1="{trunk_x}" y1="{trunk_bot}" x2="{trunk_x}" y2="{trunk_top}" stroke="black" stroke-width="2.5"/>')
    # bottom junction: flow center -> trunk, dot at center
    parts.append(f'<line x1="{cx}" y1="{trunk_bot}" x2="{trunk_x}" y2="{trunk_bot}" stroke="black" stroke-width="2.5"/>'
                 f'<circle cx="{cx}" cy="{trunk_bot}" r="7" fill="black"/>')
    stub_targets = gr_centers if gr else add_centers
    for sy in stub_targets:
        stub_end = cx + 139 if gr else cx + 25
        parts.append(arrow(trunk_x, sy, stub_end, sy, w=2.5))
        parts.append(f'<circle cx="{trunk_x}" cy="{sy}" r="6" fill="black"/>')
    if gr:
        branches = inter.get("hc_mult") or 4
        parts.append(f'<text x="{trunk_x + 26}" y="{attn_cy}" font-size="21" font-weight="bold" '
                     f'transform="rotate(-90 {trunk_x + 26} {attn_cy})" text-anchor="middle">'
                     f'{branches}× residual branches</text>')
    # layer count multiplier
    layers = inter.get("num_layers")
    if not layers:
        comps = layer_components(m)
        layers = sum(n for n, _ in comps) or None
    if layers:
        parts.append(f'<text x="{inner_x - 62}" y="{inner_bot - 18}" font-size="36" font-weight="bold" '
                     f'fill="{BLUE}">{layers} ×</text>')
    # ---- embedding + input
    emb_y = outer_bot - 92
    p, eh = pill(cx - 195, emb_y, 390, "Token embedding layer", size=25); parts.append(p)
    parts.append(arrow(cx, emb_y, cx, inner_bot + 4))
    tok_y = outer_bot + 42
    p, th = pill(cx - 155, tok_y, 310, "Tokenized text", size=25); parts.append(p)
    parts.append(arrow(cx, tok_y, cx, emb_y + eh + 4))
    parts.append(arrow(cx, tok_y + th + 62, cx, tok_y + th + 4))
    parts.append(f'<text x="{cx}" y="{tok_y + th + 102}" text-anchor="middle" font-size="23">Sample input text</text>')
    # ---- side pills (QK-Norm / RoPE) pointing into attention box
    side = []
    if inter.get("qk_norm"):
        side.append(("QK-Norm", None))
    rope = inter.get("rope_variant")
    if rope and rope != "NoPE":
        sub = None
        if inter.get("partial_rotary_factor") and inter["partial_rotary_factor"] < 1:
            sub = f"{inter['partial_rotary_factor']:.0%} of head dim"
        side.append((rope, sub))
    elif rope == "NoPE":
        side.append(("NoPE", None))
    side_parts = []
    sy = attn_cy - 30 - 46 * len(side)
    for label, sub in side[:2]:
        p, sh = pill(268, sy, 205, label, sub=sub, size=23)
        side_parts.append(p)
        side_parts.append(arrow(473, sy + sh // 2, cx - 219, attn_cy - 18 + 36 * side.index((label, sub))))
        sy += sh + 22
    # ---- left callouts
    vocab = inter.get("vocab_size_cfg")
    vocab_label = f"{round(vocab/1000)}k" if vocab else (str(m.get("vocab_size") or "").split(" ")[0] or None)
    if vocab_label:
        parts.append(callout(24, ly + 26, [[("Vocabulary size of", False)], [(vocab_label, True)]],
                             cx - 175, ly + 27))
    if is_moe and inter.get("num_experts"):
        lines = [[(fmt_int(inter["num_experts"]), True), (" experts:", False)]]
        if inter.get("experts_per_tok"):
            lines.append([(str(inter["experts_per_tok"]), True), (" routed", False)])
        if inter.get("shared_experts"):
            lines.append([("+ ", False), (str(inter["shared_experts"]), True), (" shared active", False)])
        parts.append(callout(24, (moe_cy or ly + 200) - 12, lines, cx - 155, moe_cy or ly + 200))
    elif inter.get("intermediate_size"):
        parts.append(callout(24, (moe_cy or ly + 200) - 12,
                             [[("Intermediate size", False)],
                              [(fmt_int(inter["intermediate_size"]), True)]],
                             cx - 155, moe_cy or ly + 200))
    head_lines = []
    if inter.get("linear_num_key_heads"):
        head_lines.append([("Gated DeltaNet:", False)])
        head_lines.append([(str(inter["linear_num_key_heads"]), True), (" QK heads", False)])
        if inter.get("linear_num_value_heads"):
            head_lines.append([(str(inter["linear_num_value_heads"]), True), (" V heads", False)])
    if inter.get("num_attention_heads"):
        q, kv = inter["num_attention_heads"], inter.get("num_kv_heads")
        head_lines.append([(str(q), True), (" Q heads", False)])
        if kv:
            head_lines.append([(str(kv), True), (" KV heads", False)])
    if head_lines:
        parts.append(callout(24, attn_cy - 150, head_lines, cx - 215, attn_cy - 40))
    ctx_label = fmt_ctx(m.get("context_tokens"))
    if ctx_label:
        parts.append(callout(24, attn_cy + 215, [[("Context length", False)],
                                                  [(ctx_label, True), (" native", False)]],
                             outer_x, attn_cy + 190))
    if m.get("ngram_params"):
        gb = m["ngram_params"] / 1e9
        parts.append(callout(24, tok_y + 6,
                             [[("N-gram embedding (", False), (f"{gb:.0f}B", True), (")", False)],
                              [("(bigrams/trigrams)", False)]],
                             cx - 155, tok_y + 27))
    elif inter.get("engram"):
        parts.append(callout(24, tok_y + 6, [[("Engram", True), (" token", False)],
                                              [("n-gram lookup", False)]],
                             cx - 155, tok_y + 27))
    if inter.get("hidden_size"):
        parts.append(callout(24, H - 78, [[("Embedding", False)],
                                           [("dimension of ", False),
                                            (fmt_int(inter["hidden_size"]), True)]],
                             cx - 195, emb_y + 27))
    parts.extend(side_parts)
    # ---- right insets
    ix, iw = 1160, 810
    fam = inset_family(m)
    second = "gr" if gr else ("moe" if is_moe else None)
    main_h = 905 if second else 1245
    iy = outer_top
    parts.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{main_h}" rx="44" fill="white" '
                 f'stroke="black" stroke-width="4" stroke-dasharray="0.1 11" stroke-linecap="round"/>')
    parts.append(f'<line x1="{cx + 215}" y1="{attn_cy}" x2="{ix + 4}" y2="{iy + 110}" stroke="black" '
                 f'stroke-width="3.5" stroke-dasharray="0.1 10" stroke-linecap="round"/>')
    if fam == "sparse":
        title = next((n for n in attn_names if "Sparse" in n), attn_names[-1] if attn_names else "Sparse attention")
        svg, used = matrix_inset(ix, iy + 18, iw, title, "sparse",
                                 "The current token attends to every token in selected complete "
                                 "blocks, plus visible tokens in its current incomplete block.")
    elif fam == "sliding":
        win = inter.get("sliding_window")
        svg, used = matrix_inset(ix, iy + 18, iw, "Sliding-window attention", "sliding",
                                 "Each token attends only within a local window"
                                 + (f" of {fmt_int(win)} tokens" if win else "")
                                 + "; global layers (if any) see the full context.")
    elif fam == "mla":
        svg, used = mla_inset(ix, iy + 18, iw, m)
    elif fam == "linear":
        title = attn_names[0] if attn_names else "Linear attention"
        svg, used = linear_inset(ix, iy + 18, iw, m, title)
    else:
        svg, used = gqa_inset(ix, iy + 18, iw, m)
    parts.append(svg)
    fy2 = iy + 18 + used + 30
    if fy2 < iy + main_h - 150:
        svg, _ = facts_block(ix, fy2, iw, m, max_y=iy + main_h - 36)
        parts.append(svg)
    parts.append(f'<text x="{W - 24}" y="{H - 14}" text-anchor="end" font-size="18" fill="#999">'
                 f'generated diagram · data: LLM Architecture Gallery</text>')
    if second:
        sy2 = iy + main_h + 34
        sh2 = H - sy2 - 26
        parts.append(f'<rect x="{ix}" y="{sy2}" width="{iw}" height="{sh2}" rx="44" fill="white" '
                     f'stroke="black" stroke-width="4" stroke-dasharray="0.1 11" stroke-linecap="round"/>')
        svg, _ = gr_inset(ix, sy2 + 8, iw, m) if second == "gr" else moe_inset(ix, sy2 + 8, iw, m)
        parts.append(svg)
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------- main
def main():
    today = datetime.date.today()
    cutoff = today - datetime.timedelta(days=WINDOW_DAYS)
    index = parse_index(fetch(LLMS_URL))
    recent = [r for r in index if datetime.date.fromisoformat(r["date"]) >= cutoff]
    print(f"index: {len(index)} models, {len(recent)} within 6 months (cutoff {cutoff})")

    try:
        upstream = yaml.safe_load(fetch(UPSTREAM_YML)) or {}
    except Exception as e:
        print(f"upstream snapshot fetch failed ({e}); continuing without merge")
        upstream = {}
    up_by_norm = {re.sub(r"[^a-z0-9]", "", k.lower()): v for k, v in upstream.items()}

    models = {}
    for r in recent:
        try:
            f = parse_fact_sheet(fetch(r["md"], cache=True))
        except Exception as e:
            print(f"  ! {r['name']}: fact sheet fetch failed: {e}")
            continue
        time.sleep(0.15)
        up = up_by_norm.get(re.sub(r"[^a-z0-9]", "", r["name"].lower()), {})
        scale = up.get("scale") or clean(f.get("Scale")) or ""
        mc = up.get("memory_calculator") or {}
        kv_label = up.get("kv_cache_per_token_bf16") or clean(f.get("KV cache / token (bf16)")) or "N/A"
        entry = {
            "company": up.get("company") or clean(f.get("Organization")) or r["company"],
            "date": r["date"],
            "summary": up.get("summary") or f.get("_summary") or "",
            "scale": scale,
            "context_tokens": context_tokens(up.get("context_tokens")) or context_tokens(f.get("Context window")),
            "vocab_size": up.get("vocab_size") or clean(f.get("Vocabulary size")),
            "license_name": up.get("license_name") or clean(f.get("License")),
            "decoder_type": up.get("decoder_type") or clean(f.get("Decoder type")),
            "attention": up.get("attention") or clean(f.get("Attention")),
            "layer_mix": up.get("layer_mix") or clean(f.get("Layer mix")),
            "kv_cache_per_token_bf16": kv_label,
            "highlight": up.get("highlight") or clean(f.get("Distinctive highlight")) or "",
            "aa_intelligence_index_v5": aa_value(f, "AA Intelligence Index v5"),
            "aa_intelligence_index_v4": aa_value(f, "AA Intelligence Index v4"),
            "fact_sheet": r["page"],
            "upstream_image": clean(f.get("Architecture diagram")) or up.get("image"),
        }
        if mc:
            entry["memory_calculator"] = mc
        entry["ngram_params"] = ngram_from_scale(scale)
        base = params_from_scale(scale, mc.get("parameter_count"))
        if base and not mc.get("parameter_count"):
            # resident total includes n-gram / Engram tables listed as additions
            base += entry["ngram_params"]
            em = re.search(r"([\d.]+)\s*([MBT])\s+Engram", scale or "")
            if em:
                base += int(float(em.group(1)) * {"M": 1e6, "B": 1e9, "T": 1e12}[em.group(2)])
        entry["params"] = base
        entry["kv_bytes_bf16"] = kv_bytes(kv_label)
        entry["cache_supported"] = mc.get("cache_supported", True)
        entry["cache_note"] = mc.get("cache_note") or clean(f.get("KV cache scope"))
        entry["weight_note"] = mc.get("weight_note")
        entry["source"] = "upstream-repo" if up else "live-gallery-supplement"
        cfg, cfg_url = fetch_config(f.get("_raw"))
        entry["internals"] = extract_internals(cfg, entry, f.get("_raw"))
        if cfg_url:
            entry["config_url"] = cfg_url
        slug = slugify(r["name"])
        entry["slug"] = slug
        entry["image"] = f"images/architectures/{slug}.svg"
        models[r["name"]] = entry
        print(f"  + {r['date']} {r['name']}")

    # diagrams
    img_dir = os.path.join(ROOT, "images", "architectures")
    os.makedirs(img_dir, exist_ok=True)
    keep = set()
    for name, m in models.items():
        fn = f"{m['slug']}.svg"
        keep.add(fn)
        with open(os.path.join(img_dir, fn), "w") as fh:
            fh.write(diagram_svg(dict(m, name=name)))
    for fn in os.listdir(img_dir):
        if fn not in keep:
            os.remove(os.path.join(img_dir, fn))

    ordered = dict(sorted(models.items(), key=lambda kv: kv[1]["date"], reverse=True))
    with open(os.path.join(ROOT, "models.yml"), "w") as fh:
        fh.write(f"# Models released within the last 6 months, synced {today.isoformat()} "
                 f"from the live LLM Architecture Gallery.\n# Upstream: rasbt/LLM-architecture-gallery (quarterly snapshot).\n")
        yaml.safe_dump(ordered, fh, sort_keys=False, allow_unicode=True, width=110)
    with open(os.path.join(ROOT, "models.json"), "w") as fh:
        json.dump([dict(name=k, **v) for k, v in ordered.items()], fh, indent=1, ensure_ascii=False)
    print(f"wrote {len(ordered)} models")


if __name__ == "__main__":
    main()
