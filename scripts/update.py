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
        cache_path = os.path.join(cache_dir, hashlib.sha256(url.encode()).hexdigest() + ".md")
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


# ---------------------------------------------------------------- SVG diagram
BLUE = "#1e90e8"
INNER = "#6ea3cf"
OUTER = "#d9d9d9"
DARK = "#4d4d4d"
PINK = "#f2a49b"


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


def pill(x, y, w, label, sub=None, fill="white", color="black", bold=False):
    h = 64 if sub else 48
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="black" stroke-width="2.5"/>']
    ty = y + (28 if sub else 31)
    weight = ' font-weight="bold"' if bold else ""
    out.append(f'<text x="{x + w/2}" y="{ty}" text-anchor="middle" font-size="24" fill="{color}"{weight}>{esc(label)}</text>')
    if sub:
        out.append(f'<text x="{x + w/2}" y="{y + 53}" text-anchor="middle" font-size="19" fill="{color}">{esc(sub)}</text>')
    return "\n".join(out), h


def callout(x, y, lines, tx, ty):
    """Left-side annotation with dotted leader to (tx,ty). lines: [(text, blue_prefix_len)]"""
    longest = max((len(t) for t, _ in lines), default=0)
    sx = min(x + 350, x + longest * 15 + 14)
    out = [f'<line x1="{sx}" y1="{y - 8}" x2="{tx}" y2="{ty}" stroke="black" stroke-width="3" stroke-dasharray="2 7" stroke-linecap="round"/>']
    for i, (text, blue) in enumerate(lines):
        if blue:
            out.append(
                f'<text x="{x}" y="{y + i * 34}" font-size="27" font-weight="bold">'
                f'<tspan fill="{BLUE}">{esc(text[:blue])}</tspan><tspan fill="black">{esc(text[blue:])}</tspan></text>'
            )
        else:
            out.append(f'<text x="{x}" y="{y + i * 34}" font-size="27" font-weight="bold" fill="black">{esc(text)}</text>')
    return "\n".join(out)


def diagram_svg(m):
    W, H = 1600, 1280
    cx = 640  # center of the block column
    bw = 520  # inner blue block width
    bx = cx - bw // 2
    title_lines = wrap(m["name"], 26)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
    ]
    ty = 78
    for line in title_lines[:2]:
        parts.append(f'<text x="{cx}" y="{ty}" text-anchor="middle" font-size="64" font-weight="bold" fill="{BLUE}">{esc(line)}</text>')
        ty += 68
    top = ty + 6
    # outer grey + inner blue blocks
    parts.append(f'<rect x="{bx - 70}" y="{top}" width="{bw + 140}" height="{H - top - 190}" rx="46" fill="{OUTER}" stroke="black" stroke-width="2.5"/>')
    parts.append(f'<rect x="{bx}" y="{top + 150}" width="{bw}" height="{H - top - 470}" rx="40" fill="{INNER}"/>')
    # output arrow
    parts.append(f'<line x1="{cx}" y1="{top + 30}" x2="{cx}" y2="{top - 26}" stroke="black" stroke-width="3"/>'
                 f'<path d="M {cx - 9} {top - 12} L {cx} {top - 30} L {cx + 9} {top - 12}" fill="none" stroke="black" stroke-width="3"/>')
    y = top + 34
    p, h = pill(cx - 170, y, 340, "Linear output layer"); parts.append(p); y += h + 26
    parts.append(f'<line x1="{cx}" y1="{y - 26}" x2="{cx}" y2="{y}" stroke="black" stroke-width="3"/>')
    p, h = pill(cx - 150, y, 300, "Final norm"); parts.append(p)
    # inside blue block, top-down: FFN/MoE, norm, attention, norm
    iy = top + 190
    is_moe = "moe" in (m.get("decoder_type") or "").lower() or "active" in (m.get("scale") or "")
    ffn_label = "MoE" if is_moe else "Feed-forward"
    p, h = pill(cx - 150, iy, 300, ffn_label, fill="#e8e8e8", bold=True); parts.append(p); iy += h + 30
    p, h = pill(cx - 130, iy, 260, "Norm"); parts.append(p); iy += h + 34
    # attention dark box
    attn_lines = wrap(m.get("attention") or "Attention", 30)[:4]
    ah = 56 + 30 * len(attn_lines)
    parts.append(f'<rect x="{cx - 210}" y="{iy}" width="420" height="{ah}" rx="18" fill="{DARK}" stroke="black" stroke-width="2.5"/>')
    for i, line in enumerate(attn_lines):
        parts.append(f'<text x="{cx}" y="{iy + 44 + i * 30}" text-anchor="middle" font-size="23" font-weight="bold" fill="{PINK}">{esc(line)}</text>')
    attn_cy = iy + ah // 2
    iy += ah + 34
    p, h = pill(cx - 130, iy, 260, "Norm"); parts.append(p); iy += h
    # residual line on the right inside blue block
    rx = bx + bw - 46
    parts.append(f'<path d="M {cx + 130} {top + 214} H {rx} V {iy - 24} H {cx + 130}" fill="none" stroke="black" stroke-width="2.5"/>')
    parts.append(f'<circle cx="{rx}" cy="{top + 214}" r="6" fill="black"/><circle cx="{rx}" cy="{iy - 24}" r="6" fill="black"/>')
    # layer-mix multiplier
    mix = m.get("layer_mix") or ""
    total_layers = sum(int(n) for n in re.findall(r"(\d+)\s+[A-Za-z]", mix)) or None
    if total_layers:
        parts.append(f'<text x="{bx - 58}" y="{H - 250}" font-size="34" font-weight="bold" fill="{BLUE}">{total_layers} ×</text>')
    # token embedding + input
    ey = H - 272
    p, h = pill(cx - 190, ey, 380, "Token embedding layer"); parts.append(p)
    p, h = pill(cx - 150, ey + 92, 300, "Tokenized text"); parts.append(p)
    parts.append(f'<line x1="{cx}" y1="{ey + 92}" x2="{cx}" y2="{ey + 48}" stroke="black" stroke-width="3"/>')
    parts.append(f'<text x="{cx}" y="{H - 18}" text-anchor="middle" font-size="22">Sample input text</text>')
    # left callouts
    ctx = m.get("context_tokens")
    ctx_label = f"{ctx/1048576:.0f}M" if ctx and ctx >= 1048576 else (f"{ctx//1024}k" if ctx else "?")
    parts.append(callout(24, top + 60, [("Vocabulary size of", 0), (str(m.get("vocab_size") or "—"), len(str(m.get("vocab_size") or "—")))], cx - 170, top + 58))
    scale_lines = [(s, len(s.split(" ")[0])) for s in wrap(m.get("scale") or "", 24)[:4]]
    parts.append(callout(24, top + 250, scale_lines, cx - 150, top + 214))
    parts.append(callout(24, attn_cy - 40, [("KV cache / token", 0), (f"{m.get('kv_cache_per_token_bf16') or 'N/A'} (bf16)", len(str(m.get("kv_cache_per_token_bf16") or "N/A")))], cx - 210, attn_cy))
    parts.append(callout(24, ey - 90, [("Context length", 0), (f"{ctx_label} native", len(ctx_label))], bx - 70, ey - 120))
    parts.append(callout(24, H - 120, [(m.get("company") or "", 0), (str(m.get("date") or ""), len(str(m.get("date") or "")))], cx - 150, ey + 116))
    # right inset: layer mix + highlight
    ix, iy2, iw = 1010, top, 540
    ih = H - top - 190
    parts.append(f'<rect x="{ix}" y="{iy2}" width="{iw}" height="{ih}" rx="42" fill="white" stroke="black" stroke-width="4" stroke-dasharray="2 10" stroke-linecap="round"/>')
    parts.append(f'<line x1="{cx + 210}" y1="{attn_cy}" x2="{ix + 6}" y2="{iy2 + 90}" stroke="black" stroke-width="3.5" stroke-dasharray="2 8" stroke-linecap="round"/>')
    yy = iy2 + 66
    parts.append(f'<text x="{ix + iw/2}" y="{yy}" text-anchor="middle" font-size="32" font-weight="bold">Layer mix</text>'); yy += 52
    for line in wrap(mix or "—", 34)[:5]:
        parts.append(f'<text x="{ix + 36}" y="{yy}" font-size="25">{esc(line)}</text>'); yy += 36
    yy += 26
    parts.append(f'<text x="{ix + iw/2}" y="{yy}" text-anchor="middle" font-size="32" font-weight="bold">Decoder</text>'); yy += 52
    for line in wrap(m.get("decoder_type") or "—", 34)[:3]:
        parts.append(f'<text x="{ix + 36}" y="{yy}" font-size="25">{esc(line)}</text>'); yy += 36
    yy += 26
    parts.append(f'<text x="{ix + iw/2}" y="{yy}" text-anchor="middle" font-size="32" font-weight="bold">Highlight</text>'); yy += 52
    for line in wrap(m.get("highlight") or m.get("summary") or "—", 36)[:10]:
        if yy > iy2 + ih - 90:
            break
        parts.append(f'<text x="{ix + 36}" y="{yy}" font-size="24">{esc(line)}</text>'); yy += 34
    parts.append(f'<text x="{ix + iw/2}" y="{iy2 + ih - 34}" text-anchor="middle" font-size="20" fill="#888">generated diagram · data: LLM Architecture Gallery</text>')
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
