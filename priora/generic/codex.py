"""Optional Codex account backend. One ephemeral thread per Agent."""

import time
from pathlib import Path


class CodexPlanner:
    def __init__(self, folder, *, timeout=420):
        self.folder = Path(folder).resolve()
        self.timeout = timeout
        self.server = self.pending = self.turn = None

    def start(self, instructions, tools):
        # Reuse only the account transport, never start a benchmark controller.
        from priora.robocoliseum.controller import EFFORT, MODEL, transport

        if self.server is not None or self.turn is not None:
            raise RuntimeError("Planner already running")
        server = self.server = transport(self.folder)
        server.request(
            "initialize",
            {
                "clientInfo": {"name": "priora-generic", "version": "1"},
                "capabilities": {"experimentalApi": True},
            },
            30,
        )
        server.notify("initialized", {})
        work = str(self.folder / "work")
        self.common = {
            "cwd": work,
            "model": MODEL,
            "permissions": "rollout_agent",
            "runtimeWorkspaceRoots": [work],
            "approvalPolicy": "never",
            "approvalsReviewer": "auto_review",
        }
        info = server.request(
            "thread/start",
            {
                **self.common,
                "modelProvider": "openai",
                "config": {"model_reasoning_effort": EFFORT},
                "developerInstructions": instructions,
                "dynamicTools": tools,
                "ephemeral": True,
                "allowProviderModelFallback": False,
            },
            45,
        )
        if (info.get("model"), info.get("modelProvider")) != (MODEL, "openai"):
            raise RuntimeError("Unexpected model or provider")
        self.thread, self.effort = info["thread"]["id"], EFFORT

    def call(self, items, success):
        if self.turn is None:
            content = [
                {"type": "text", "text": item["text"]}
                if "text" in item
                else {"type": "image", "url": item["imageUrl"]}
                for item in items
            ]
            self.turn = self.server.request(
                "turn/start",
                {
                    **self.common,
                    "effort": self.effort,
                    "threadId": self.thread,
                    "input": content,
                },
                45,
            )["turn"]["id"]
        else:
            self.server.reply(self.pending, {"success": success, "contentItems": items})
            self.pending = None
        deadline = time.monotonic() + self.timeout
        while (remaining := deadline - time.monotonic()) > 0:
            event = self.server.next_message(remaining)
            method = event.get("method")
            params = event.get("params") or {}
            if method == "item/tool/call":
                if (params.get("threadId"), params.get("turnId")) != (
                    self.thread,
                    self.turn,
                ):
                    raise RuntimeError("Wrong episode or turn")
                self.pending = event["id"]
                return params["tool"], params["arguments"]
            if method == "turn/completed" or "id" in event:
                raise RuntimeError("Session ended or requested an unsupported action")
        raise TimeoutError("Planner did not provide a tool call")

    def close(self):
        server, self.server = self.server, None
        if server is not None:
            try:
                server.close()
            finally:
                server.temp.cleanup()
