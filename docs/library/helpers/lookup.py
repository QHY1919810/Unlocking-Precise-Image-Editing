"""Find PIECE image checks or read one verified historical example, offline."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


HERE = Path(__file__).resolve().parent
ALIASES = {
    "位移": "centroid", "平移": "centroid", "移动": "centroid", "重心": "centroid",
    "中心": "centroid", "质心": "centroid", "displacement": "centroid",
    "translation": "centroid", "shift": "centroid", "movement": "centroid",
    "连通域": "components", "轮廓": "edges", "边缘": "edges", "边界": "edges",
    "换色": "palette", "颜色": "palette", "调色板": "palette", "recolor": "palette",
    "色彩": "palette", "color": "palette", "直方图": "histogram", "裁剪": "crop",
    "放大": "crop", "局部": "crop", "保留": "preservation", "背景": "preservation",
    "background": "preservation", "网格": "grid", "角度": "orientation",
    "旋转": "orientation", "rotation": "orientation", "半径": "radial",
    "圆环": "radial", "圆": "radial", "ring": "radial", "包围盒": "bounds",
    "扫描线": "scanlines", "chart": "chart_", "图表": "chart_", "统计": "statistics",
    "心形": "paint_0046", "heart": "paint_0046",
}


def show(index, path):
    expected = next((x for x in index["records"] if x["path"] == path), None)
    if expected is None:
        raise ValueError("Unknown path. Choose a path from index.json")
    data = (HERE / "helpers.tar.xz").read_bytes()
    if hashlib.sha256(data).hexdigest() != index["archive_sha256"]:
        raise ValueError("Archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as archive:
        member = archive.getmember(path)
        if not member.isfile() or member.size > 1_000_000:
            raise ValueError("Expected a small regular source file")
        source = archive.extractfile(member).read()
    if hashlib.sha256(source).hexdigest() != expected["sha256"]:
        raise ValueError("Source checksum mismatch")
    return source.decode("utf-8")


def find(index, terms):
    terms = [ALIASES.get(t.lower(), t.lower()) for t in terms]
    for row in index["records"]:
        where = row["path"].lower()
        fields = {row["form"], *row["topics"], *(f.lower() for f in row["functions"])}
        if all(t in fields or t in where for t in terms):
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("terms", nargs="*", help="match all keywords, case IDs or exact topic labels")
    p.add_argument("--show", help="print verified source for a single archive member")
    p.add_argument("--json", action="store_true", help="print JSON records")
    p.add_argument("--limit", type=int, default=10, help="maximum results, 0 for all")
    args = p.parse_args()
    index = json.loads((HERE / "index.json").read_text(encoding="utf-8"))
    if args.show is not None:
        if args.terms or args.json:
            p.error("--show takes a path by itself")
        try:
            print(show(index, args.show), end="")
        except (ValueError, OSError, tarfile.TarError, KeyError) as exc:
            p.error(str(exc))
        return
    if args.limit < 0:
        p.error("--limit must be nonnegative")
    hits = list(find(index, args.terms))
    rows = hits[:args.limit or None]
    if args.json:
        print(json.dumps({"total": len(hits), "records": rows}, indent=2))
    else:
        print(f"{len(rows)} of {len(hits)} sources")
        for row in rows:
            print(row["path"], row["form"], ", ".join(row["topics"]), sep="\t")


if __name__ == "__main__":
    main()
