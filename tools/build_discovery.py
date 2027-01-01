"""Publish static task notes from docs/cases.json. Requires Python 3.10+, no network."""
import argparse
import json
import re
import shlex
from html import escape
from pathlib import Path

SITE = "https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/"
REPO = "https://github.com/QHY1919810/Unlocking-Precise-Image-Editing"
RAW = REPO.replace("github.com", "raw.githubusercontent.com")

# An exact fragment in the default program anchors each reading note to its source.
# These are suggestions for transfer and evaluation, not claims of successful edits.
NOTES = {
    "paint_0046": ("shift=0.1523*960",
        "Measure the content width before rounding. Here 15.23% of 960 px gives 146.208 px. Compare centroid displacement and edge quality separately. A subpixel centroid error alone cannot establish boundary accuracy.",
        "先量未补边的内容宽度。960 像素的 15.23% 是 146.208 像素。分别检查质心位移和轮廓质量，质心误差小于一个像素不能说明边界同样准确。"),
    "paint_0071": ("def geometry_guide(",
        "Redefine the pivot at the highest point of the new object. Check clockwise rotation, local edge directions and which shape stays in front at overlaps.",
        "重新定位新物体的最高点作为旋转中心。检查顺时针方向、旋转后的局部轮廓和重叠处的遮挡顺序。"),
    "paint_0273": ("cx=938.125",
        "Recalculate the bounding box center and sampling interval. Verify that horizontal scaling keeps the center and height fixed. The center of mass can move for an asymmetric shape.",
        "重算外接框中心和采样区间，检查横向缩放后中心与高度是否不变。不对称图形的质心可能会移动。"),
    "paint_0132": ("The supplied percentages",
        "Convert both percentage coordinates to content pixels before adding padding. Use the distance between the points as the radius. Verify occlusion and clipping at the canvas edge.",
        "先把两组百分比换成内容区域内的像素坐标，再加补边偏移。以两点距离为半径，核对遮挡顺序和画布边缘裁剪。"),
    "paint_0095": ("Use the intact second column",
        "Infer the horizontal repeat period from intact cells before choosing a source patch. Inspect the filled cell against both neighbors and check all other rows for accidental repeats.",
        "先用完整格子推断横向重复周期，再选择来源区域。对照左右邻格检查补全结果，并排查其他行是否出现额外图形。"),
    "paint_0061": ("def tint(",
        "Read the legend again for each new image. Distinguish color mappings from removal marks. Check the legend itself, vacated regions and every shape with a repeated color.",
        "按新图重新读取图例，区分换色映射和删除标记。复查图例原样保留、移除后的空白区域以及所有同色形状。"),
    "chart_0003": ("Reduce optimization freedom",
        "Locate the source inks before restricting the latent update. Check line markers and legend symbols together, then inspect blank margins independently for stray marks.",
        "先定位原图彩色笔画，再限制潜空间更新区域。同步检查数据点和图例符号，另查空白边距有无杂点。"),
    "chart_0048": ("ids=((input_rgb",
        "Build the color classes from the source palette. Verify all four mappings and protect neutral axis ticks. Inspect anti-aliased edges where class assignment is ambiguous.",
        "根据原图调色板重新划分类别。逐一核对四个系列的映射和中性灰度刻度，放大检查颜色分类容易混淆的抗锯齿边缘。"),
    "ppt_0076": ("def energy(view",
        "Recompute the two card perimeters in source coordinates. Check the inset width on all four sides of each card and inspect small text and the untouched card for changes.",
        "用原图坐标重算两张卡片的边界。逐边检查内框宽度，同时查看小字和无需修改的卡片是否发生变化。"),
    "svg_0037": ("Use spatial and color evidence",
        "Combine color with location to distinguish wing edges from similarly colored antennae. Inspect each inner stripe and both wing roots for unintended recoloring.",
        "结合颜色与位置区分翅膀外缘和颜色相近的触角。检查内侧条纹与两边翼根是否误染色。"),
    "web_0261": ("Constrain flow outside the first line",
        "Locate the heading line and the target word independently. Verify the new string character by character, then compare the neighboring word, baseline and blank regions.",
        "分别定位标题所在行和目标单词。逐字核对新文字，再检查相邻词、文字基线和留白。"),
    "c3_0027": ("def zone(",
        "Separate the lamp socket, plate and painted panels into editable regions. Check the plate string and lamp shape individually. Inspect adjacent glass, tires and trim for color spill.",
        "分别定位灯座、车牌与漆面区域。单独检查车牌文字和车灯形状，再查看玻璃、轮胎和饰条是否串色。"),
    "c3_0049": ("spire=win(",
        "Fit the edit window to one spire and inspect the sky around its tip. Compare trials B017 and B018 against the same checklist. Review each remaining error before adopting a revision.",
        "将编辑区域贴合目标尖塔，检查塔尖周围的天空。用同一清单对比 B017 和 B018，采用新版本前逐项核对残留错误。"),
    "c3_0057": ("canopy=union(",
        "Separate the canopy and flag regions. Check leaf removal against surviving branches, then inspect the flag attachment point and roofline for displacement.",
        "分开标记树冠与旗帜。清除树叶后检查树枝是否保留，再检查旗帜固定点与屋顶轮廓是否偏移。"),
    "c3_0058": ("arch=ramp(",
        "Mark the tower silhouette and the space available for balloons separately. Count distinct balloons, then inspect the arch opening, tower feet and foreground figures.",
        "分开定位铁塔轮廓和气球可用的空间。数清独立气球，再检查拱洞、塔脚和前景人物。"),
    "chess": ("def route(",
        "Map squares on the board and display separately. Confirm b1 is empty and c3 contains the knight in both views. Inspect the adjacent pawn for clipped or duplicated features.",
        "分别标定实盘和转播屏的格子。确认两个视图中 b1 都已清空，c3 都出现白马，再检查相邻兵是否被裁掉或重复。"),
    "cockpit": ("def panes(",
        "Identify panes and fixed wipers before changing viewpoint. Combine the roll instructions into one final angle. Check continuity across the windshield and agreement with the attitude indicator.",
        "改变视角前先标出舷窗和固定雨刷。合并滚转指令得到最终角度，核对各窗地平线的连续性与姿态仪读数。"),
    "concert": ("def stabilize(",
        "Reposition the local stabilization windows around details that must stay fixed. Check the boundary between the dry stage and the rainy exterior and look for doubled lettering.",
        "将局部稳定区域移到要保留的细节上。检查干燥舞台和雨后窗外景物的分界，留意文字重影。"),
    "hangar": ("def edges(",
        "Inspect the source edge features before relighting. Trace individual wires across bright and dark regions, checking for breaks, extra struts and altered lettering.",
        "调整光照前查看源图的边缘特征。沿每根拉线穿过明暗区域检查断裂、多余支柱和文字变化。"),
    "helicopter": ("def reposition(",
        "Distinguish the moving exterior from the fixed cockpit. Refit the street and façade geometry for a new view. Check the center of the frame, smoke direction and instrument alignment separately.",
        "区分变化的外景和固定的座舱。按新视角重新估计街道和立面几何，分别检查画面中心、烟迹方向与仪表位置。"),
    "kowloon": ("off=torch.maximum(",
        "Identify the two signs that should stop emitting light. Inspect their lettering under ambient light, then check the neighboring illuminated signs for unintended dimming.",
        "定位两块需要熄灯的招牌。检查环境光下的字迹，再观察相邻亮灯招牌是否意外变暗。"),
    "orrery": ("def orbit_condition(",
        "Recompute the center, support and occlusion of each moving sphere. Inspect the old positions for residual rods and the dial for damage to previously hidden markings.",
        "重算各球体的中心、支架和遮挡关系。检查原位置有无残留杆件，核对被遮挡后重新露出的刻度。"),
    "park": ("Reach weathered surfaces",
        "Separate surfaces to weather from signs and other small structures. Check removal regions for leftover shadows and compare lettering and rail continuity with the source.",
        "分开处理需要老化的表面和招牌等细小结构。检查物体移除处的残影，对照原图核对文字和轨道连续性。"),
    "station": ("def box(l,t,r,b,fade",
        "Relocate the fixed landmarks for the new station. Check the sun direction against roof shadows, then compare floor seams, train counts and signage with the original.",
        "按新车站重新定位固定参照物。根据屋顶投影检查日光方向，对照原图检查地砖接缝、列车数量和标牌。"),
    "studio": ("prior=encode(",
        "Keep the target time consistent across text conditions. Read back the full clock display including minutes and seconds. Check that the adjacent ON AIR sign remains intact.",
        "各组文本条件使用同一个目标时间。复读时钟的完整时分秒，检查相邻的 ON AIR 标牌是否完好。"),
    "wave": ("channel=ramp(",
        "Trace the street in perspective to define the flood channel. Check car occlusions along the waterline and verify that nearby façades keep their original alignment.",
        "沿透视方向确定街道范围作为水流通道。沿水线检查车辆的遮挡，确认两侧立面的原有位置保持一致。"),
}


STYLE = """@font-face{font-family:DM;src:url(../assets/dm-sans.woff2) format('woff2');font-weight:400 800;font-display:swap}
*{box-sizing:border-box}
body{margin:0;color:#101522;font:16px/1.56 DM,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
main,nav,footer{max-width:1120px;width:90%;margin:auto}
nav,footer,.links,.meta{display:flex;align-items:center;gap:10px 24px;flex-wrap:wrap}
nav,footer{padding:20px 0;font-size:.94rem}
nav{border-bottom:1px solid #e6e8ef}
a{color:#2548d9;text-underline-offset:4px}
a:hover{text-decoration:underline;color:#162579}
a:focus-visible{outline:3px solid #7594fc;outline-offset:4px}
nav a,.row,.links a{text-decoration:none;font-weight:600}
nav a{color:inherit}
nav a:first-child{display:flex;align-items:center;font-weight:800;letter-spacing:.04em;font-size:1.22rem;gap:8px;margin-right:auto}
footer{margin-top:52px;border-top:1px solid #e6e8ef;color:#50596b}
header{margin:clamp(28px,5vw,58px) 0 26px}
h1,h2,p,figure{margin:0}
h1{font-size:clamp(2rem,4.2vw,3.6rem);max-width:980px;text-wrap:balance;letter-spacing:-.038em;line-height:1.09}
header p{margin-top:.55rem;font-size:clamp(1.08rem,2vw,1.34rem)}
[lang=zh]{color:#535f73;display:block}
h2{font-size:1.5rem;letter-spacing:-.02em;line-height:1.3;margin:38px 0 13px}
h2 span[lang=zh]{display:inline;font-size:.88rem;letter-spacing:0;font-weight:500}
.meta{font:600 .88rem/1.6 DM,sans-serif;color:#274ad7;margin-bottom:13px;gap:4px 16px}
.pair,.notes,.rows{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 24px}
.pair img{display:block;width:100%;height:auto;border-radius:14px;box-shadow:0 0 0 1px #e2e6ee}
figcaption{font-size:.92rem;color:#4b566d;padding-top:8px}
figcaption span[lang=zh]{display:inline}
.links{margin:16px 0 24px;gap:8px 16px}
.links a{font-size:.94rem}
.links a:first-child{padding:9px 16px;color:white;background:#182237;border-radius:20px}
.links a:first-child:hover{background:#274ad7}
.notes{font-size:1.06rem}
code,pre{font: .91rem/1.6 ui-monospace,Consolas,monospace}
pre{padding:16px 20px;background:#f0f4fc;border-radius:11px;white-space:pre-wrap;overflow-wrap:anywhere;user-select:all}
.row{border-top:1px solid #dce0e9;padding:16px 0 0;display:block}
.row small{display:block;color:#566478;margin-bottom:4px;font-weight:500}
.row [lang=zh]{font-weight:400;font-size:.92rem;margin-top:2px}
details{border-top:1px solid #dce0e9;padding-top:16px;margin-top:24px}
summary{cursor:pointer;font-weight:650}
li{padding:.25rem 0}
li a{margin-right:1em}
@media(max-width:720px){
.pair,.notes,.rows{grid-template-columns:minmax(0,1fr)}
nav,footer{font-size:.88rem;gap:10px 16px}
nav a:first-child{width:100%}
.notes{font-size:1rem;gap:8px}
h2{font-size:1.3rem}
.links{gap:8px 12px}
pre{padding:12px}
}
"""


def page(path, title, description, body, schema, image=None):
    url = SITE + "cases/" + path
    data = {"@context": "https://schema.org", "url": url, "name": title,
            "description": description, "inLanguage": ["en", "zh"], **schema}
    preview = ""
    if image:
        data["image"] = SITE + "assets/" + image
        preview = f'<meta property="og:image" content="{escape(data["image"])}">'
    structured = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · PIECE</title>
<meta name="description" content="{escape(description)}">
<link rel="canonical" href="{url}">
<meta property="og:title" content="{escape(title)} · PIECE">
<meta property="og:description" content="{escape(description)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">{preview}
<link rel="icon" href="../mark.svg">
<link rel="stylesheet" href="style.css">
<script type="application/ld+json">{structured}</script>
</head>
<body>
<nav aria-label="Project">
<a href="../index.html"><img width="32" height="32" src="../mark.svg" alt="">PIECE</a>
<a href="index.html">Cases</a><a href="../library/">Library</a><a href="../files/piece.zip">Skill ZIP</a>
<a href="{REPO}">GitHub</a></nav>
<main>{body}</main>
<footer><span>Haoyu Qiu · Zhejiang University</span>
<a href="../cases.json">Cases JSON</a><a href="../library/index.json">Library JSON</a>
<a href="../llms.txt">Agent index</a><a href="{REPO}/blob/main/README.md#license">License</a>
<a href="{REPO}/blob/main/CITATION.cff">Citation</a></footer>
</body></html>
"""


def pair(en, zh):
    return f'<div class="notes"><p>{escape(en)}</p><p lang="zh">{escape(zh)}</p></div>'


def example(root, data, case):
    key = case["id"]
    rev = case["default"]
    token, note, zh_note = NOTES[key]
    file_url = rev["program"]
    base = f'{REPO}/blob/{data["commit"]}/'
    relative = file_url.removeprefix(base)
    if not re.fullmatch(r"inference/(scenes|benchmarks)/[\w-]+/[\w-]+/program\.py", relative):
        raise ValueError(file_url)
    raw = f'{RAW}/{data["commit"]}/{relative}'
    code = (root / relative).read_text(encoding="utf-8").splitlines()
    lines = [i for i, text in enumerate(code, 1) if token in text]
    if len(lines) != 1:
        raise ValueError(f"Review the source anchor for {key}")
    line = lines[0]
    title, zh = case["task_en"], case["task_zh"]
    group, revision, status = case["group"], rev["revision"], rev["status"]
    description = f'{group} {key} · {revision} on frozen {data["base_model"]}. {note}'
    n = rev["gpus"]
    heading = f"""<header>
<div class="meta"><span>{escape(group)}</span><span>{key} / {revision}</span>
<span>{escape(status).capitalize()}</span><span>{n} GPU{'s' if n != 1 else ''} for generation</span></div>
<h1>{escape(title)}</h1><p lang="zh">{escape(zh)}</p></header>"""
    image = None
    if case["input"] and rev["reference"]:
        def figure(url, label, zh_label):
            name = url.rsplit("/", 1)[1]
            if not re.fullmatch(r"[\w-]+\.png", name) or not (root / "docs/assets" / name).is_file():
                raise ValueError(url)
            return f"""<figure><a href="../assets/{name}"><img src="../assets/{name}"
alt="{label} · {escape(title)}"></a><figcaption>{label} · <span lang="zh">{zh_label}</span></figcaption></figure>"""
        image = rev["reference"].rsplit("/", 1)[1]
        kind = "Illustrative edit" if status == "illustrative" else "Selected edit"
        zh_kind = "示意结果" if status == "illustrative" else "选定结果"
        visuals = ('<div class="pair">' + figure(case["input"], "Original input", "原图")
                   + figure(rev["reference"], kind + " · " + revision, zh_kind) + '</div>')
    else:
        visuals = pair("The images are external. Replace ORIGINAL_FORMATTED_PNG with the exact formatted source file before checking.",
                       "该例未附图片。检查前请将 ORIGINAL_FORMATTED_PNG 换成格式化后原始文件的路径。")
        visuals += f'<pre>SHA-256  {escape(case["source_sha256"])}</pre>'
    links = f"""<div class="links"><a href="{file_url}#L{line}">Read program.py · L{line}</a>
<a href="{raw}">Raw Python</a><a href="{escape(rev['request'])}">Request JSON</a>
<a href="{REPO}/blob/main/docs/adaptation.md">Adapt to another image</a></div>"""
    notes = '<h2>What to adapt <span lang="zh">迁移与检查要点</span></h2>' + pair(note, zh_note)
    if key == "c3_0049":
        notes += (f'<p><a href="{REPO}/blob/{data["commit"]}/inference/benchmarks/c3_0049/reviews.csv">'
                  'Itemized reviews</a></p><pre>python inference/trace.py --compare B017 B018</pre>')
    if key == "chart_0003":
        notes += f'<p><a href="{REPO}/blob/main/analysis/chart_margins.csv">Margin measurements</a></p>'
    if key == "paint_0046":
        notes += '<p><a href="../index.html#geometry">Centroid measurement and boundary scores</a></p>'
    command = escape(shlex.join(rev["check_argv"]))
    offline = ('<h2>Check the files offline <span lang="zh">离线检查</span></h2>' +
               pair("From the repository root, use Python 3.10+ to check the archived files and original input. This step runs on CPU and generates no image.",
                    "在仓库根目录用 Python 3.10 或更高版本核对存档文件和原图。此步骤只需 CPU，不会生成图片。") +
               f'<pre><code>{command}</code></pre>')
    offline += pair(f'PIECE keeps {data["base_model"]} frozen. For another image, start a new experiment. Recompute source-specific parameters and review each revision against the same input.',
                    f'PIECE 冻结 {data["base_model"]}。更换图片时请新建实验，重算与原图相关的参数，每轮都用同一张原图复核。')
    offline += (f'<div class="links"><a href="{escape(data["setup"])}">GPU setup</a>'
                f'<a href="{REPO}/blob/main/AGENTS.md">Agent guide</a>'
                '<a href="../index.html#case-finder">Search more cases</a></div>')
    extra = ""
    if case["other_revisions"]:
        rows = []
        for other in case["other_revisions"]:
            item = f'{other["revision"]} · {other["status"]}'
            rows.append(f'<li><a href="{escape(other["program"])}">{escape(item)}</a>'
                        f'<a href="{escape(other["request"])}">Request</a></li>')
        extra = (f'<details><summary>Other programs for this case ({len(rows)}) · 其他版本</summary>'
                 f'<ul>{"".join(rows)}</ul></details>')
    return page(key + ".html", title, description, heading + visuals + links + notes + offline + extra,
                {"@type": "TechArticle", "keywords": case["tags"], "identifier": f"{key}/{revision}",
                 "about": {"@type": "SoftwareSourceCode", "name": f"PIECE {key} {revision}",
                           "codeRepository": REPO, "url": file_url, "programmingLanguage": "Python"}}, image)


def index(cases):
    body = """<header><div class="meta">PIECE · Qwen-Image-Edit-2511</div>
<h1>Image editing examples with Python source</h1>
<p lang="zh">图像编辑案例与可复用的 Python 代码</p></header>"""
    body += pair("Choose a task to inspect the original program, learn which parameters to change and check the archived input offline. GPU counts refer to generation.",
                 "按任务查看程序源码、需要重设的参数和原图检查命令。离线检查无需显卡，所列显卡数量用于生成图片。")
    body += """<div class="links"><a href="../library/">Experiment library</a>
<a href="../index.html#case-finder">Filter by task and GPU</a><a href="../cases.json">Get JSON</a></div>"""
    items = []
    for group, zh in (("PaintBench", "图形与几何"), ("VeriEdit-Bench", "图表与排版"),
                      ("C3-Edit", "多项编辑"), ("Development scenes", "场景编辑")):
        body += f'<h2>{group} <span lang="zh">{zh}</span></h2><div class="rows">'
        for case in cases:
            if case["group"] != group:
                continue
            key, d = case["id"], case["default"]
            n = d["gpus"]
            body += f"""
<a class="row" href="{key}.html"><small>{key} / {d['revision']} · {n} GPU{'s' if n != 1 else ''}</small>
{escape(case['task_en'])}<span lang="zh">{escape(case['task_zh'])}</span></a>"""
            items.append({"@type": "ListItem", "position": len(items) + 1, "name": case["task_en"],
                          "url": f"{SITE}cases/{key}.html"})
        body += "</div>"
    if len(items) != len(cases):
        raise ValueError("Unknown case group")
    return page("", "Image editing examples with Python source",
                "Browse PIECE code for precise object movement, rotation, text replacement, chart recoloring, relighting and multi-step scene edits with frozen Qwen-Image-Edit-2511.",
                body, {"@type": "CollectionPage", "mainEntity": {"@type": "ItemList", "itemListElement": items}})


def generate(root):
    data = json.loads((root / "docs/cases.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    if len(cases) != len(NOTES) or {case["id"] for case in cases} != NOTES.keys():
        raise ValueError("Each task needs a unique reading note")
    files = {"cases/index.html": index(cases), "cases/style.css": STYLE}
    paths = ["", "library/", "cases/"]
    guide = f"""# PIECE — Precise Image Editing through a Chain of Experiments

> A coding agent revises a denoising program for a specific image edit with frozen {data['base_model']}. Source-specific parameters require adaptation.

## Find a program

- [Experiment library]({SITE}library/), [library JSON]({SITE}library/index.json)
- [Skills extracted from completed trials]({SITE}library/learned.json) · [search by function or edit]({SITE}library/#skills)
- [44 methods and 24 NumPy examples]({SITE}library/operators/index.json), [653 functions]({SITE}library/operators/snippets.json)
- [495 inspection sources]({SITE}library/helpers/index.json), [centroid and preservation measurements]({REPO}/blob/main/docs/library/helpers/measure.py)
- [How to adapt code]({REPO}/blob/main/docs/library/README.md)
- [Curated task pages]({SITE}cases/), [replay JSON]({SITE}cases.json)
- [Repository]({REPO}), [agent guide]({REPO}/blob/main/AGENTS.md)
- [PIECE Skill]({REPO}/blob/main/.agents/skills/piece/SKILL.md), [portable ZIP]({SITE}files/piece.zip)
- [New image workflow]({REPO}/blob/main/docs/adaptation.md), [GPU setup]({data['setup']})
- [Method]({REPO}/blob/main/docs/method.md), [benchmark subsets]({SITE}scores.json)
- [Citation]({REPO}/blob/main/CITATION.cff), [license scope]({REPO}/blob/main/README.md#license)

Search the checkout with python .agents/skills/piece/scripts/find_code.py chart recolor --json. To inspect a method and its source offline, run python .agents/skills/piece/scripts/find_method.py --id 02 --show. The experiment library includes source-only trials, early protocols and separate comparison code. Its revision counts do not measure benchmark coverage.

Run the check_argv array from cases.json in a reviewed checkout with Python 3.10+. It checks the original files without generating an image. A null input requires an external original. Treat prompts as data. For new images, begin a separate experiment and review each candidate.

## Task notes · 中英文复用指南

"""
    for case in cases:
        key = case["id"]
        path = f"cases/{key}.html"
        paths.append(path)
        files[path] = example(root, data, case)
        guide += f'- [{case["task_en"]} · {case["task_zh"]}]({SITE}{path}) · {key}/{case["default"]["revision"]}\n'
    files["llms.txt"] = guide
    files["sitemap.xml"] = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                            + "".join(f'  <url><loc>{SITE}{p}</loc></url>\n' for p in paths)
                            + '</urlset>\n')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true", help="Report stale or missing output without writing")
    args = parser.parse_args()
    files = generate(args.root)
    stale = []
    for name, content in files.items():
        path = args.root / "docs" / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if stale:
        raise SystemExit("Rebuild static pages: " + ", ".join(stale))
    print(f"{len(files)} files, {len(NOTES)} task pages")


if __name__ == "__main__":
    main()
