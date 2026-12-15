"""Build the data for the project page from Tables 3–8 of arXiv:2612.22936v1."""
import csv
import json
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "website" / "data"
DIMS = ["Generalization", "Precision", "Long-Horizon", "Memory", "Open"]
SYSTEMS = {"full": "PRIORA-Full", "rgb": "PRIORA-RGB"}


def rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def build():
    tasks = rows("priora-runs.csv")
    comparison = rows("comparison.csv")
    seed2 = rows("rgb-seed2.csv")
    usage = rows("usage.csv")
    tokens = rows("tokens.csv")
    families = json.loads((DATA / "catalog.json").read_text())["families"]
    assert {t["task"]: t["dimension"] for t in tasks} == {
        f["id"]: f["dimension"] for f in families
    }
    assert len(tasks) == 42 and len({m["system"] for m in comparison}) == 21
    assert len(comparison) == 21 and len(seed2) == 10 and len(usage) == 2
    assert len(tokens) == 7 and len(rows("subsets.csv")) == 3
    assert sum(int(t["rgb_steps"] or 0) for t in tasks) == 302295
    for t in tasks:
        assert int(t["full_episodes"]) == 15
        if t["dimension"] == "Open":
            assert not any(v for k, v in t.items() if k.startswith("rgb_"))
        else:
            assert int(t["rgb_episodes"]) == 15
            parts = [float(t[f"rgb_{mode}_pct"]) for mode in ("wall", "edit", "direct_eef")]
            assert abs(sum(parts) - 100) < .011

    methods = []
    for i, row in enumerate(comparison):
        name = row["system"]
        methods.append({
            "id": f"system-{i}", "name": name, "type": row["architecture"],
            "model": row["agent_model"], "rsi": row["RSI"], "rule": row["rule_difference"],
            "independent": bool(row["independent"]),
            "dims": {k: float(row[k]) for k in DIMS if row[k]},
            "trackSR": float(row["Non-Open"]),
            "avg": float(row["All"]) if row["All"] else None,
        })

    runs = {}
    for key, system in SYSTEMS.items():
        method = next(m for m in methods if m["name"] == system)
        method["id"] = "priora" if key == "full" else "priora-track"
        selected = [t for t in tasks if t[key + "_episodes"]]
        rates = {t["task"]: int(t[key + "_successes"]) * 100 / 15 for t in selected}
        assert all(0 <= v <= 100 for v in rates.values())
        method["family"] = rates
        runs[key] = []
        for include_open in ([False, True] if key == "full" else [False]):
            dims = DIMS if include_open else DIMS[:4]
            by_dim = []
            subset = [t for t in selected if t["dimension"] in dims]
            for dim in dims:
                group = [t for t in subset if t["dimension"] == dim]
                by_dim.append(mean(rates[t["task"]] for t in group))
                assert round(by_dim[-1], 2) == method["dims"][dim]
            sr = method["avg" if include_open else "trackSR"]
            assert round(mean(by_dim), 2) == sr
            runs[key].append({
                "episodes": len(subset) * 15,
                "successes": sum(int(t[key + "_successes"]) for t in subset),
                "meanSR": sr,
            })

        cost = next(r for r in usage if r["system"] == system)
        total = next(r for r in tokens if r["category"] == "Total")
        assert cost["mean_total_tokens"] == total[key + "_tokens"]
        assert cost["mean_gpt_usd"] == total[key + "_usd"]
        assert int(cost["episodes"]) == 5 * int(cost["tasks"]) == 170
        estimate = sum(float(r["usd_per_million"]) * int(r[key + "_tokens"])
                       for r in tokens if r["category"] in ("Cached", "Uncached", "Output"))
        assert round(estimate / 1e6, 2) == float(cost["mean_gpt_usd"])

    assert [(r["successes"], r["episodes"]) for r in runs["full"]] == [(458, 510), (541, 630)]
    for scope in ("main", "all_completed"):
        group = {r["dimension"]: r for r in seed2 if r["scope"] == scope}
        assert set(group) == set(DIMS[:4] + ["Non-Open"])
        for field in ("episodes", "successes"):
            assert sum(int(group[d][field]) for d in DIMS[:4]) == int(group["Non-Open"][field])
        if scope == "main":
            for d in DIMS[:4] + ["Non-Open"]:
                subset = [t for t in tasks if t["rgb_episodes"] and d in ("Non-Open", t["dimension"])]
                assert int(group[d]["successes"]) == sum(int(t["rgb_successes"]) for t in subset)
                assert int(group[d]["episodes"]) == len(subset) * 15
                expected = mean([int(t["rgb_successes"]) * 100 / 15 for t in subset])
                if d == "Non-Open":
                    expected = runs["rgb"][0]["meanSR"]
                assert float(group[d]["mean_sr_pct"]) == round(expected, 2)
    return {"source": "https://arxiv.org/abs/2612.22936v1", "methods": methods,
            "runs": runs, "seed2": seed2, "usage": usage}


if __name__ == "__main__":
    (DATA / "paper.json").write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
