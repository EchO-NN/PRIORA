from pathlib import Path
from types import SimpleNamespace

import pytest

from priora.robocoliseum.controller import transport


@pytest.mark.parametrize("fast", [None, "0", "1"])
def test_fast_mode_is_scoped_to_the_episode(tmp_path, monkeypatch, fast):
    monkeypatch.delenv("PRIORA_BASE_URL", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    if fast is None:
        monkeypatch.delenv("PRIORA_RC_FAST", raising=False)
    else:
        monkeypatch.setenv("PRIORA_RC_FAST", fast)
    (tmp_path / "auth.json").write_text("{}")
    config = tmp_path / "config.toml"
    config.write_text('model = "unchanged"\n')

    def server(argv, folder, *, env):
        return SimpleNamespace(home=Path(env["CODEX_HOME"]))

    monkeypatch.setattr("priora.robodojo.skill.transport.StdioAppServer", server)
    client = transport(tmp_path / "episode")
    with client.temp:
        assert client.home != tmp_path
        setting = client.home / "config.toml"
        if fast == "1":
            assert setting.read_text() == 'service_tier = "priority"\n'
        else:
            assert not setting.exists()
    assert not client.home.exists()
    assert config.read_text() == 'model = "unchanged"\n'
