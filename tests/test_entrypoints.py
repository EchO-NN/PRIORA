"""Exercise the four commands without a simulator, credentials or an actuator."""

import ast
from importlib.util import resolve_name
import json
from pathlib import Path

import pytest

from priora import cli


def test_platforms(capsys):
    cli.main([])
    help_text = capsys.readouterr().out
    assert set(cli.ADAPTERS) == {"behavior", "robocoliseum", "robodojo", "generic"}
    assert all(name in help_text for name in cli.ADAPTERS)


@pytest.mark.parametrize("platform", cli.ADAPTERS)
def test_command_help(platform, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main([platform, "--help"])
    assert result.value.code == 0
    assert f"priora {platform}" in capsys.readouterr().out


def test_offline_example(capsys):
    cli.main(["generic"])
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "offline" and result["preview"] and result["finish"]
    assert result["estimate"]["a"]["xyz_m"] == pytest.approx([0, 0, 0.5])


@pytest.mark.parametrize("command", ["cases", "check", "run"])
def test_legacy_dojo_commands(command, monkeypatch):
    from priora.robodojo import cli as dojo

    monkeypatch.setattr(dojo, "main", lambda args: args)
    assert cli.main([command, "--panel", "custom"]) == [command, "--panel", "custom"]


def test_import_boundaries():
    """An adapter can use core, but must not require another adapter."""
    root = Path(cli.__file__).parent
    for name in ("core", *cli.ADAPTERS):
        for path in (root / name).rglob("*.py"):
            package = ".".join(path.parent.relative_to(root.parent).parts)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    prefix = resolve_name(
                        "." * node.level + (node.module or ""), package
                    )
                    imports = [prefix + "." + alias.name for alias in node.names]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for module in imports:
                    parts = module.split(".")
                    if (
                        parts[0] == "priora"
                        and len(parts) > 1
                        and parts[1] in cli.ADAPTERS
                    ):
                        assert parts[1] == name, (
                            f"{path}:{node.lineno} imports {module}"
                        )
