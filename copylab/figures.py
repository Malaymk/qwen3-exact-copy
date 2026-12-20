"""Regenerate the overview and slice comparison with Pillow and Noto Sans CJK."""
from PIL import Image, ImageDraw, ImageFont
from .replay import ROOT, panel, hits

rows = panel("blind")
ink, muted, mint, coral = "#10263E", "#9EBBD2", "#57E1C0", "#FFAB91"


def canvas(height, color):
    global im, draw
    im = Image.new("RGB", (2000, height*2), color)
    draw = ImageDraw.Draw(im)


def label(x, y, value, size, color, weight="Regular", anchor="lm"):
    font = ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size*2, index=2)
    draw.text((2*x, 2*y), value, font=font, fill=color, anchor=anchor)


def box(x, y, w, h, color, radius=8):
    draw.rounded_rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), radius*2, color)


def save(name):
    im.save(ROOT / "docs" / (name + ".png"), optimize=True)


canvas(355, ink)
a, b = (hits(rows, k) for k in "AB")
label(36, 39, "给定目标片段，能否连空格一起抄对？", 29, "white", "Bold")
label(961, 39, "QWEN3-8B    /    LoRA-SFT", 17, mint, "Bold", "rm")
box(36, 81, 449, 240, "#1A3855", 14)
label(58, 109, "盲测 0000   /   末行节选      · 表示空格", 18, "#C1D7EB")
r, p = rows[0]
assert r["id"] == "blind-0000"
for i, (name, value, color) in enumerate([
        ("目标", r["target"], "white"), ("原模型", p["A"], coral), ("SFT", p["B"], mint)]):
    y = 161 + i*58
    label(58, y, name, 19, color, "Bold")
    line = value.split("\n")[-1]
    label(146, y, "…" + line.rstrip(" ")[-12:], 21, "white")
    for j in range(2):
        x = 377 + 38*j
        box(x, y-16, 31, 33, "#294E63" if line.endswith("  ") else "#583C42", 5)
        label(x+15, y, "·" if line.endswith("  ") else "×", 23, color, "Bold", "mm")
label(526, 108, f"合成盲测  /  {len(rows):,} 题  /  字节级完全匹配率", 19, muted)
label(523, 166, f"{len(a)/len(rows):.2%}", 48, "white", "Bold")
label(727, 166, "→", 36, muted)
label(784, 166, f"{len(b)/len(rows):.2%}", 48, mint, "Bold")
label(526, 226, f"提升 {(len(b)-len(a))*100/len(rows):.2f} 个百分点", 24, mint, "Bold")
box(526, 258, 434, 1, "#35516A", 0)
label(526, 291, f"修复 {len(b-a)} 题     /     保持正确 {len(a&b)} 题     /     回退 {len(a-b)} 题", 19, "white")
save("overview")

canvas(552, "#F3F7FA")
label(34, 40, "哪种字符最容易抄错？", 29, ink, "Bold")
label(965, 41, "每格为答对题数，满分 128   ·   颜色越深，正确率越高", 17, "#466379", anchor="rm")
for j, title in enumerate(["A   原模型", "D   直接 GRPO", "B   直接 SFT", "G   两阶段 SFT"]):
    label(327+181*j, 98, title, 19, ink, "Bold", "mm")
for i, (key, name) in enumerate(zip(
        "trailing_spaces zero_width indent tab literal_escape accent_composed accent_decomposed plain".split(),
        "尾随空格 零宽字符 缩进 制表符 转义字符 组合式重音 分解式重音 普通文本".split())):
    subset = [pair for pair in rows if pair[0]["profile"] == key]
    assert len(subset) == 128
    y = 147 + i*51
    label(35, y, name, 20, ink, "Bold" if i < 2 else "Regular")
    for j, k in enumerate("ADBG"):
        n = len(hits(subset, k))
        color = tuple(round(s+(e-s)*n/128) for s, e in zip((232,239,245),(0,100,101)))
        x = 327+181*j
        box(x-87, y-22, 174, 44, color)
        label(x, y, str(n), 21, "white" if n >= 88 else ink, "Bold", "mm")
save("slices")
