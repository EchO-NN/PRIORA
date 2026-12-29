"""Build a local decision-by-decision RGB review from a captured run."""

import argparse
import html
import json
from pathlib import Path

import msgpack

from ..core.vision import data_uri, views


def make(folder):
    folder = Path(folder)
    title = json.loads((folder / "config.json").read_text())["task"]
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "review.html").open("w", encoding="utf-8") as out:
        out.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PRIORA decision review</title>
<style>
body{max-width:1300px;margin:3em auto;padding:0 3%;font:16px/1.55 system-ui;color:#143553;background:#f6f8fb}
article{margin:2em 0;padding:1em;border-radius:10px;background:white;box-shadow:0 1px 4px #1231}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:15px}
img{width:100%;display:block}details{margin-top:1em}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style><body><small>PRIORA / RoboColiseum II</small>""")
        out.write(f"<h1>{html.escape(title)}</h1>")
        if summary["verification_only"]:
            out.write(
                "<p>Probe or limited motion budget. Exclude this run from evaluation.</p>"
            )
        with (folder / "events.jsonl").open() as log:
            for line in log:
                event = json.loads(line)
                if event["event"] != "send":
                    continue
                frame = int(event["frame"])
                source = folder / f"{frame}.msgpack"
                if not source.is_file():
                    raise FileNotFoundError(
                        "Decision images require a run with --capture."
                    )
                p = msgpack.unpackb(source.read_bytes(), raw=False)["params"]
                tool = html.escape(event["tool"])
                out.write(
                    f"<article><h2>Frame {frame} · {tool} · {int(event['steps'])} steps</h2>"
                )
                out.write(f"<p>{html.escape(p['prompt'])}</p><section>")
                for name, im in views(p).items():
                    data = data_uri(im["image_data"])
                    out.write(
                        f'<div>{html.escape(name)}<img loading="lazy" alt="RGB" src="{data}"></div>'
                    )
                args = html.escape(json.dumps(event["args"], indent=2))
                out.write(
                    f"</section><details><summary>Command</summary><pre>{args}</pre></details></article>"
                )
        out.write("</body></html>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make(parser.parse_args().folder)
