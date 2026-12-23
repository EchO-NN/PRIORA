"""Build the README's static overview from the same episodes as the web heatmap."""
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "website" / "robocoliseum"


def render(data):
    groups = defaultdict(lambda: defaultdict(list))
    for row in data["episodes"]:
        groups[row["group"]][row["task"]].append(row)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1330" height="950" viewBox="0 0 1330 950" role="img" aria-labelledby="caption">',
        '<title id="caption">RoboColiseum II outcomes by task and robot across ten episodes. Green cells mark successes.</title>',
        '<rect width="1330" height="950" rx="16" fill="#f8faff"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#152b50">',
    ]

    def label(x, y, text, size=15, weight=400, color="#152b50", align="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{align}">{escape(text)}</text>')

    def tile(x, y, success):
        color = "#117765" if success else "#f4cfbd"
        parts.append(f'<rect x="{x}" y="{y}" width="17" height="18" rx="3" fill="{color}"/>')

    label(26, 40, "RoboColiseum II", 25, 700)
    label(240, 40, "50 task and robot pairs  /  10 episodes each", 17, 400, "#53647d")
    tile(849, 24, True)
    label(875, 39, "Success")
    tile(951, 24, False)
    label(977, 39, "Failure")
    label(1304, 39, "Score out of 100", 15, 400, "#53647d", "end")
    for col, names in enumerate((["crsemb"], ["finemanip", "dexmanip", "wbc"])):
        left = 25 + 660 * col
        y = 80
        for key in names:
            label(left, y, data["groups"][key], 18, 700, "#214fa5")
            for n in range(10):
                label(left + 351 + 21 * n, y, str(n + 1), 13, 600, "#53647d", "middle")
            for off, text in ((584, "SR"), (635, "Score")):
                label(left + off, y, text, 14, 600, "#53647d", "end")
            y += 26
            for task in groups[key].values():
                ordered = sorted(task, key=lambda e: e["number"])
                assert [e["number"] for e in ordered] == list(range(1, 11))
                label(left, y, ordered[0]["title"], 14)
                label(left + 332, y, ordered[0]["robot"], 13, 400, "#53647d", "end")
                for n, row in enumerate(ordered):
                    tile(left + 342 + n * 21, y - 14, row["success"])
                sr = 100 * mean(e["success"] for e in ordered)
                score = 100 * mean(e["weighted"] for e in ordered)
                label(left + 584, y, f"{sr:.0f}%", 14, 600, align="end")
                label(left + 635, y, f"{score:.1f}", 14, align="end")
                y += 28
            y += 13
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    manifest = json.loads((ROOT / "episodes.json").read_text(encoding="utf8"))
    (ROOT / "heatmap.svg").write_text(render(manifest), encoding="utf8")
