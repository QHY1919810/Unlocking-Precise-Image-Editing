"""Create the public task catalog and portable PIECE skill from a clean release."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/piece"
REPO = "https://github.com/QHY1919810/Unlocking-Precise-Image-Editing"
# Pin historical cases independent of edits to the live score tables.
SNAPSHOT = "49d27d19971b71a3b9b0922cf16c91f3a666abbd"
MANIFEST = "57ac6539b8133fe3e3a236e91313bd4f5686a268aff0b443d423a263543bcee8"

# Short task labels describe the request, not the degree of success.
TASKS = """c3_0027|Replace a car taillight and edit the plate and paint|替换汽车尾灯并修改车牌与车漆|object-replacement,vehicle,text-editing,recolor
c3_0049|Revise a street scene and turn one church spire into glass|修改街景，将右侧教堂尖塔改为玻璃|local-edit,material,review,CoE,1187,实验链,复核
c3_0057|Remove leaves from a tree and replace a flag|移除树叶并替换旗帜|removal,object-replacement
c3_0058|Light up the Eiffel Tower and add three balloons|点亮埃菲尔铁塔并添加三个热气球|counting,lighting,object-insertion
chart_0003|Recolor chart lines, markers and matching legend symbols|图表折线、标记与图例同步换色|chart,recolor,legend,改色,margin
chart_0048|Recolor four data series in a chart|图表四组数据系列换色|chart,recolor,改色
chess|Move a knight from b1 to c3 on a chessboard and broadcast display|移动国际象棋棋子，实盘和转播屏同步跳马|chess,move,spatial-consistency,白马,棋盘,移动棋子
cockpit|Change aircraft attitude consistently across windows and instruments|改变飞机姿态，舷窗和仪表保持一致|rotation,viewpoint,consistency,座舱
concert|Relight a concert hall and change the outdoor weather|音乐厅室内打光与室外雨后夜景|lighting,weather,photorealism,音乐会
hangar|Relight a biplane hangar at dusk while preserving thin wires|黄昏机库双翼机打光，保留细拉线|lighting,relighting,thin-structures,飞机
helicopter|Show a flyover and an explosion from a helicopter cockpit|直升机飞越街道，座舱视角的爆炸效果|viewpoint,flyover,helicopter
kowloon|Turn off selected storefront signs in a night street scene|九龙夜景定向熄灭指定招牌|lighting,signs,street,夜景
orrery|Render an antique mechanical orrery at night|夜间机械天体仪渲染|rendering,lighting,style
paint_0046|Translate the yellow heart right by 15.23% of the 960-pixel content width|黄色心形平移，向右移动 960 像素内容宽度的 15.23%|geometry,translation,move,centroid,subpixel,heart,几何,亚像素,质心,爱心,位移
paint_0061|Recolor and remove shapes according to a legend|按图例换色并删除指定形状|legend,recolor,removal,改色
paint_0071|Rotate the red shape 246 degrees clockwise about its highest point|红色图形绕最高点顺时针旋转 246 度|geometry,rotation,pivot,几何
paint_0095|Fill in a missing shape in a 3 by 6 pattern|补全三行六列图案中缺失的形状|pattern,completion,reasoning,推理
paint_0132|Draw a yellow circle from a center and a boundary point|按给定圆心与边界点画黄色圆形|geometry,circle,coordinates,几何,坐标
paint_0273|Scale a yellow triangle to 47% of its width with fixed bounding box center|三角形水平缩放至原宽的 47%，固定外接框中心|geometry,scaling,resize,triangle,几何,缩小
park|Age a coastal amusement park and remove temporary objects|海滨游乐园老化与物体移除|removal,aging,material
ppt_0076|Add inset green frames to two slide cards|为幻灯片上的两张卡片添加绿色内边框|slide,frame,layout,幻灯片
station|Relight a train station with morning sunlight|火车站晨光打光与场景还原|lighting,relighting,photorealism
studio|Change the hour on a broadcast studio clock|修改电视演播室时钟的小时数字|text-editing,clock,local-edit,文字,电视台
svg_0037|Recolor only the darkest outer bands of butterfly wings|仅修改蝴蝶翅膀最深色外边缘的颜色|recolor,local-edit,border,换色,改色
wave|Depict a tsunami flooding a city street|将城市街道改成海啸洪水场景|weather,water,scene
web_0261|Replace STUDIO with NEW IN in a website heading|替换网页标题文字并保持其余内容|text-editing,website,typography,局部编辑"""


def build(root):
    commit = SNAPSHOT
    if sha256((root / "inference/manifest.json").read_bytes()).hexdigest() != MANIFEST:
        raise SystemExit("Review labels and pin the new public manifest and commit.")
    labels = {
        k: (en, zh, keys.split(","))
        for k, en, zh, keys in (line.split("|") for line in TASKS.splitlines())
    }
    grouped = defaultdict(list)
    manifest = json.loads((root / "inference/manifest.json").read_bytes())
    for row in manifest["programs"]:
        grouped[row["case"]].append(row)
    if set(grouped) != set(labels):
        raise SystemExit(f"Update TASKS for these cases: {sorted(set(grouped) ^ set(labels))}")

    def link(path, raw=False):
        if not (root / path).is_file():
            raise FileNotFoundError(path)
        if raw:
            return (
                f"https://raw.githubusercontent.com/{REPO.split('github.com/')[1]}/{commit}/{path}"
            )
        return f"{REPO}/blob/{commit}/{path}"

    cases = []
    for case, rows in sorted(grouped.items()):
        en, zh, tags = labels[case]
        (default,) = [r for r in rows if r["status"] in ("selected", "illustrative")]

        def item(r):
            folder = "inference/" + r["folder"] + "/"
            source = r["input"]
            check = [
                "python",
                "inference/run.py",
                "replay",
                r["case"],
                "--revision",
                r["revision"],
                "--check-only",
            ]
            if not source:
                check += ["--source", "ORIGINAL_FORMATTED_PNG"]
            return {
                "revision": r["revision"],
                "status": r["status"],
                "gpus": r["gpus"],
                "program": link(folder + "program.py"),
                "request": link(folder + "request.json", True),
                "reference": link("docs/assets/" + r["reference"], True)
                if r["reference"]
                else None,
                "check_argv": check,
            }

        example = {
            "id": case,
            "group": default["group"],
            "task_en": en,
            "task_zh": zh,
            "tags": tags,
            "input": link("docs/assets/" + default["input"], True) if default["input"] else None,
            "source_sha256": default["source_sha256"],
            "default": item(default),
            "other_revisions": [item(r) for r in rows if r != default],
        }
        if case in ("paint_0046", "paint_0273"):
            example["measurement"] = link("analysis/geometry.csv")
        if case == "c3_0049":
            example["review"] = link("inference/benchmarks/c3_0049/reviews.csv")
        cases.append(example)
    return {
        "schema_version": 1,
        "method": "PIECE",
        "full_name": "Precise Image Editing through a Chain of Experiments",
        "mechanism": "Chain of Experiments (CoE)",
        "base_model": "Qwen-Image-Edit-2511",
        "repository": REPO,
        "commit": commit,
        "manifest": link("inference/manifest.json", True),
        "setup": f"{REPO}/blob/main/inference/README.md",
        "license_notes": f"{REPO}/blob/{commit}/README.md#license",
        "scope": "Task labels describe requested edits. Replay requires the original source. An external agent or person must review edits and implement revisions for new requests.",
        "usage": "Run check_argv from the repository root. This only validates files and syntax. gpus describes generation. Null input means that the original PNG must be obtained separately. Do not execute unreviewed program code.",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify the published files without writing"
    )
    args = parser.parse_args()
    encoded = (json.dumps(build(ROOT), ensure_ascii=False, indent=2) + "\n").encode()
    for path in (ROOT / "docs/cases.json", SKILL / "references/cases.json"):
        if args.check:
            if path.read_bytes() != encoded:
                raise SystemExit(f"Stale catalog: {path}")
        else:
            path.write_bytes(encoded)
    library = ROOT / "docs/library"
    for name, source in [
        ("library.json", "index.json"),
        ("learned.json", "learned.json"),
        ("operators.json", "operators/index.json"),
        ("operators.tar.xz", "operators/operators.tar.xz"),
    ]:
        path = SKILL / "references" / name
        raw = (library / source).read_bytes()
        if args.check:
            if path.read_bytes() != raw:
                raise SystemExit(f"Stale library file: {path}")
        else:
            path.write_bytes(raw)
    members = {
        f"piece/{file}": (SKILL / file).read_bytes()
        for file in (
            "SKILL.md",
            "agents/openai.yaml",
            "scripts/find_cases.py",
            "scripts/find_code.py",
            "scripts/find_method.py",
            "scripts/find_learned.py",
            "references/learned.json",
            "references/library.json",
            "references/operators.json",
            "references/operators.tar.xz",
            "references/reuse.md",
            "references/replay.md",
            "references/experiment.md",
            "references/cases.json",
        )
    }
    members["piece/LICENSE"] = (ROOT / "LICENSE").read_bytes()
    target = ROOT / "docs/files/piece.zip"
    if not args.check:
        with ZipFile(target, "w") as z:
            for name, data in members.items():
                z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(target) as z:
        if z.namelist() != list(members) or any(z.read(n) != data for n, data in members.items()):
            raise SystemExit("Rebuild the skill archive.")
    print("Verified the PIECE catalog and all skill files.")


if __name__ == "__main__":
    main()
