"""Per-episode Codex account configuration shared by all four entry points."""

import json
import os
from pathlib import Path

MODEL = os.getenv("PRIORA_MODEL", "gpt-6.3-astra")
EFFORT = os.getenv("PRIORA_EFFORT", "xhigh")


def toml_value(value):
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(json.dumps(k) + " = " + toml_value(v) for k, v in value.items())
            + " }"
        )
    return json.dumps(value)


def transport(folder):
    agent = folder / "work"
    agent.mkdir(parents=True)
    from .transport import StdioAppServer

    if os.getenv("PRIORA_BASE_URL"):
        raise ValueError(
            "This controller uses Codex account login. Unset PRIORA_BASE_URL."
        )
    cfg = {
        "model": MODEL,
        "model_provider": "openai",
        "model_reasoning_effort": EFFORT,
        "forced_login_method": "chatgpt",
        "sqlite_home": str(folder / "runtime_db"),
        "log_dir": str(folder / "runtime_logs"),
        "default_permissions": "rollout_agent",
        "permissions.rollout_agent.extends": ":workspace",
        "permissions.rollout_agent.filesystem": {str(agent): "write"},
        "features.shell_tool": False,
        "features.view_image": False,
        "features.memories": False,
        "memories.generate_memories": False,
        "memories.use_memories": False,
        "web_search": "disabled",
    }
    if url := os.getenv("PRIORA_CODEX_OVERLOAD_FIX_URL"):
        cfg["openai_base_url"] = url
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "TZ",
            "CODEX_HOME",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
        )
        or k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
    }
    env.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    argv = ["codex", "app-server", "--stdio", "--strict-config"]
    for k, v in cfg.items():
        argv += ["-c", k + "=" + toml_value(v)]
    import tempfile

    root = Path("/run/user") / str(os.getuid())
    temp = tempfile.TemporaryDirectory(
        prefix="rua-session-", dir=root if root.is_dir() else None
    )
    home = Path(temp.name)
    try:
        auth = (
            Path(os.getenv("CODEX_HOME", Path.home() / ".codex")).expanduser()
            / "auth.json"
        )
        if not auth.is_file():
            raise RuntimeError("Sign in with Codex CLI before running --policy gpt.")
        (home / "auth.json").symlink_to(auth.resolve())
        if os.getenv("PRIORA_RC_FAST") == "1":
            (home / "config.toml").write_text('service_tier = "priority"\n')
        env["CODEX_HOME"] = str(home)
        transport = StdioAppServer(argv, folder, env=env)
    except BaseException:
        temp.cleanup()
        raise
    transport.temp = temp
    return transport
