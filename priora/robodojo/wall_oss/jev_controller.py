"""Jev screens WALL proposals. GPT supervises corrections until it approves WALL again."""

import base64
import json
import time

from ..io import InputError, write_json
from ..skill.candidate_preview import add_candidate_images
from ..skill.network_recovery import is_network_error
from ..teacher_history import append_dialogue
from . import jev_progress
from .client import WallCodexPolicy, WallTools
from .jev_gate import JevUnavailable, encoded


class PlanningTransportUnavailable(RuntimeError):
    """The provider terminated the planning turn without returning a result."""


def review_summary(packet):
    # Keep the entire numeric proposal. Repeated camera descriptors and detailed
    # simulator receipts remain accessible in the linked per-call result.
    keys = (
        "episode_id",
        "step_id",
        "sim_time_s",
        "remaining_steps",
        "instruction",
        "policy_instruction",
        "jev_decision",
        "gpt_takeover_review",
        "progress_plan",
        "current_state",
        "current_eef",
        "grasp_feedback",
        "student_eef_trajectory",
        "candidate_trajectory",
        "execution_step_limits",
        "camera_intrinsics",
        "camera_geometry",
        "dense_geometry",
        "gpt_episode_history",
        "request_id",
        "executed_request_id",
        "next_call",
    )
    summary = {key: packet[key] for key in keys if key in packet}
    prior = packet.get("previous_result") or {}
    summary["previous_execution"] = {
        key: prior[key]
        for key in (
            "source",
            "start_tick",
            "end_tick",
            "executed_steps",
            "takeover_trigger",
        )
        if key in prior
    }
    return summary


class GatedPolicy(WallCodexPolicy):
    review_rule = jev_progress.RULE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        file = self.workspace / "SKILL.md"
        text = file.read_text()
        if "No Jev or other automatic reviewer is running." in text:
            before, tail = text.split(
                "No Jev or other automatic reviewer is running.", 1
            )
            file.write_text(
                before
                + self.review_rule
                + "\nWhen a separate demonstration"
                + tail.split("When a separate demonstration", 1)[1]
            )

    def customize_prompt(self, prompt):
        result = super().customize_prompt(prompt)

        def adapt(text):
            begin = text.find("No Jev or other automatic reviewer is running.")
            end = text.find("When a separate demonstration", begin)
            if begin < 0 or end < 0:
                raise ValueError("WALL workflow prompt changed")
            return text[:begin] + self.review_rule + "\n" + text[end:]

        for p in self.agent_workspace.rglob("SKILL.md"):
            p.write_text(adapt(p.read_text()))
        return adapt(result).replace(
            "FIRST call pi05_infer with the COMPLETE native task instruction.",
            "The initial WALL candidate uses the COMPLETE native task instruction.",
        )

    def customize_tool_specs(self, specs):
        specs = super().customize_tool_specs(specs)
        by_name = {x["name"]: x for x in specs}
        schema = by_name["wall_set_subtask"]["inputSchema"]
        schema["properties"] = {
            k: v for k, v in schema["properties"].items() if k == "goal"
        }
        schema["properties"].update(
            progresses=jev_progress.ITEMS_SCHEMA,
            active_progress=dict(
                type="integer",
                minimum=1,
                description="Index in the replacement plan (1-based). Defaults to 1.",
            ),
        )
        by_name["wall_set_subtask"]["description"] = (
            "Change the WALL subtask or replace its full ordered progress plan "
            "during GPT review; a new plan with the same goal is allowed. Supply the full list and current index. "
            "Keep both by omitting this tool. No physical action is executed."
        )
        by_name["robodojo_execute"]["description"] = (
            "Execute the pending proposal. Edit or EEF returns the next WALL proposal for your review. Approving unmodified WALL (student) hands subsequent screening back to Jev. Returns at the next review or native termination."
        )
        specs.append(
            dict(
                type="function",
                name="wall_review_candidate",
                description="Read the pending WALL proposal and observation, with Jev scores when Jev referred it. The host attaches the observation to the conversation and returns only a receipt. Does not move the robot.",
                inputSchema=dict(
                    type="object", properties={}, additionalProperties=False
                ),
            )
        )
        return specs

    def deliver_tool_result(
        self, identifier, *, turn_id, name, items, success, result_path
    ):
        # The CLI code-mode bridge flattens dynamic-tool image blocks into a JS
        # string. Only a short receipt may pass through that bridge.
        packet = json.loads(items[0]["text"])
        history = packet.get("gpt_episode_history", {})
        review_key = (
            turn_id,
            packet.get("episode_id"),
            packet.get("request_id"),
            packet.get("step_id"),
            (packet.get("progress_plan") or {}).get("plan_revision"),
        )
        is_review = success and bool(
            (packet.get("jev_decision") or packet.get("gpt_takeover_review"))
            and packet.get("request_id")
        )
        receipt = "OK" if success else "Rejected"
        already_attached = (
            is_review
            and name in ("wall_review_candidate", "wall_set_subtask")
            and review_key == getattr(self, "_attached_review", None)
            and not history.get("new_frames")
        )
        delivered = True
        if not already_attached:
            if is_review:
                packet = review_summary(packet)
            text = (
                f"Robot service {name} returned "
                + ("success" if success else "a rejection")
                + f". Full recorded packet: {result_path}\n"
                + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
            )
            inputs = [dict(type="text", text=text)]
            for item in items[1:]:
                if item["type"] == "inputImage":
                    inputs.append(dict(type="image", url=item["imageUrl"]))
                elif item["type"] == "inputText":
                    inputs.append(dict(type="text", text=item["text"]))
                else:
                    raise ValueError(
                        "Unexpected robot observation item: " + item["type"]
                    )
            try:
                ack = self.transport.request(
                    "turn/steer",
                    dict(threadId=self.thread_id, expectedTurnId=turn_id, input=inputs),
                    min(self.timeout, 30),
                )
                if ack.get("turnId") != turn_id:
                    raise RuntimeError(
                        "Observation delivery acknowledged for another turn"
                    )
            except (RuntimeError, TimeoutError, OSError) as exc:
                # The robot handler already ran. Supply the exact local evidence
                # and keep the history cursor so the next read can redeliver it.
                delivered = False
                receipt = (
                    ("Tool completed." if success else "Tool rejected.")
                    + f" Observation delivery unconfirmed. Read {result_path} for the result and image paths. "
                    "Do not repeat an executed action."
                )
                write_json(
                    result_path.with_suffix(".delivery_error.json"),
                    dict(
                        tool=name,
                        turn_id=turn_id,
                        result_path=str(result_path),
                        error_type=type(exc).__name__,
                    ),
                )
            if delivered and is_review:
                self._attached_review = review_key
        self.transport.reply(
            identifier,
            dict(success=success, contentItems=[dict(type="inputText", text=receipt)]),
        )
        return delivered

    def describe_initial_stage(self, goal, image_path):
        """One non-acting turn in the episode's GPT conversation before the first Jev call."""
        text = (
            "Planning only. The attached main-camera RGB image is the initial observation. "
            "The current goal is: "
            + goal
            + "\n"
            + jev_progress.PLAN_GUIDE
            + " Avoid adding success "
            "conditions or describing any action as already achieved. "
            "Keep the goal as given. Return only the requested JSON, without tool calls."
        )
        schema = dict(
            type="object",
            properties=dict(progresses=jev_progress.ITEMS_SCHEMA),
            required=["progresses"],
            additionalProperties=False,
        )
        image_url = "data:image/jpeg;base64," + base64.b64encode(
            encoded(image_path)
        ).decode("ascii")
        turn_id = self._turn(text, image_url=image_url, output_schema=schema)
        reply = None
        deadline = time.monotonic() + self.timeout
        while True:
            event = self.transport.next_message(max(0, deadline - time.monotonic()))
            method, params = event.get("method"), event.get("params", {})
            if params.get("threadId") != self.thread_id:
                continue
            if method == "item/tool/call" and params.get("turnId") == turn_id:
                self.transport.reply(
                    event["id"],
                    dict(
                        success=False,
                        contentItems=[
                            dict(
                                type="inputText",
                                text="Planning only. Return the possible process as JSON.",
                            )
                        ],
                    ),
                )
            if (
                method == "item/completed"
                and params.get("turnId") == turn_id
                and params["item"]["type"] == "agentMessage"
            ):
                reply = params["item"]["text"]
            if method == "turn/completed" and params["turn"]["id"] == turn_id:
                error = params["turn"].get("error")
                if params["turn"].get("status") == "failed" and (
                    is_network_error(error)
                    or "workspace routing discovery failed" in str(error).lower()
                ):
                    raise PlanningTransportUnavailable(str(error))
                if params["turn"].get("status") != "completed" or not reply:
                    raise RuntimeError(
                        f"Initial GPT planning turn did not complete: {error}"
                    )
                break
        answer = json.loads(reply)
        plan = jev_progress.plan(answer.get("progresses"))
        append_dialogue(
            self.dialogue_path,
            dict(
                role="assistant",
                thread_id=self.thread_id,
                turn_id=turn_id,
                step_id=0,
                text=reply,
            ),
        )
        write_json(
            self.workspace / "initial_stage_plan.json",
            dict(
                thread_id=self.thread_id,
                turn_id=turn_id,
                goal=goal,
                image=str(image_path),
                plan_version=jev_progress.VERSION,
                **answer,
            ),
        )
        return plan


def approved_response(request, steps, goal, direction):
    previous = ((request.get("previous_result") or {}).get("assessment") or {}).get(
        "task_progress"
    ) or {}
    reason = "Jev (typesafe): no review event reached the margin."
    return dict(
        request_id=request["request_id"],
        mode="student",
        steps=int(steps),
        reason=reason,
        assessment=dict(
            task_progress=dict(
                verified_completed=previous.get("verified_completed", []),
                currently_attempting=goal,
                remaining=previous.get("remaining", [goal]),
            ),
            current_subgoal=goal,
            execution_status="not_started" if request["step_id"] == 0 else "uncertain",
            execution_evidence=reason,
            expected_next_intent=goal,
            predicted_next_intent="Reviewed WALL candidate",
            intent_status="aligned" if direction == "aligned" else "uncertain",
            intent_evidence=reason,
        ),
    )


class GatedWallTools(WallTools):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.jev = jev_progress.ProgressJev(self.output / "jev")
        self.observe_wall_frames = self.jev.observe_frames
        self.replan_pending = False
        self.pending_review = None
        self.service_handlers.update(
            robodojo_execute=self.reviewed_execute,
            wall_review_candidate=self.current_review,
            wall_set_subtask=self.new_goal,
            pi05_infer=self.retry_inference,
        )

    def close(self):
        try:
            for session in self.jev.sessions.values():
                session.close()
        finally:
            super().close()

    def current_review(self):
        if (
            self.phase != "execute"
            or self.pending_review is None
            or self.request["request_id"] != self.pending_review["request_id"]
        ):
            raise InputError("No pending WALL candidate for GPT review")
        return self.pending_review

    def audit(self, entry):
        with (self.output / "jev" / "decisions.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    def _queue_review(self, packet, record, field):
        self._combined_decision = len(
            self.history
        )  # GPT can also replace this pending proposal's goal.
        self.pending_review = dict(packet, **{field: record})
        self.pending_review["progress_plan"] = dict(
            **self.jev.snapshot(),
            goal=self.jev.stage["goal"],
            progresses=self.jev.stage["progresses"],
        )
        return self.pending_review

    def route(self, packet, *, initial_planner=None):
        while not packet.get("rollout_finished"):
            if self.phase == "infer":
                # Inference-only recovery, including a failed replacement. No motion is repeated.
                args = {k: v for k, v in self.next_call().items() if k != "tool"}
                try:
                    proposal = super().infer(**args)
                except InputError as exc:
                    if self.phase != "infer":
                        raise RuntimeError("Unexpected WALL inference state") from exc
                    write_json(
                        self.output / "jev" / "waiting_wall.json",
                        dict(step_id=self.tick, error=str(exc)),
                    )
                    time.sleep(5)
                    continue
                packet = {**packet, **proposal, "wall_candidate_status": "ready"}
            if self.phase != "execute":
                raise RuntimeError("Cannot bind Jev to a pending WALL proposal")
            while self.jev.stage is None:
                if initial_planner is None:
                    raise RuntimeError(
                        "Preparing the first candidate requires the GPT stage planner"
                    )
                goal = self.obs["instruction"]
                try:
                    process = initial_planner(
                        goal, self.observation_path.parent / "cam_high.png"
                    )
                except PlanningTransportUnavailable as exc:
                    write_json(
                        self.output / "jev" / "waiting_planner.json",
                        dict(
                            step_id=self.tick,
                            request_id=packet["request_id"],
                            error=str(exc),
                        ),
                    )
                    time.sleep(60)
                    continue
                self.jev.set_stage(self, goal, process)
                (self.output / "jev" / "waiting_planner.json").unlink(missing_ok=True)
            packet = add_candidate_images(self, packet, tool="pi05_infer")
            # Use the last physically executed command so a rejected correction or a goal
            # change cannot acquire or release supervision, even if inference had to retry.
            previous = next(
                (h for h in reversed(self.history) if h["executed_steps"] > 0), None
            )
            if self.replan_pending or (
                previous and previous["response"]["mode"] in ("edit", "eef")
            ):
                record = dict(
                    episode_id=self.episode,
                    step_id=self.tick,
                    request_id=packet["request_id"],
                    decision="gpt_followup",
                    previous_request_id=previous["response"]["request_id"]
                    if previous
                    else None,
                    previous_mode=previous["response"]["mode"] if previous else None,
                    reason="plan_replaced"
                    if self.replan_pending
                    else "after_correction",
                )
                self.audit(record)
                return self._queue_review(packet, record, "gpt_takeover_review")
            while True:
                try:
                    scores = self.jev.assess(self, packet)
                    (self.output / "jev" / "waiting_provider.json").unlink(
                        missing_ok=True
                    )
                    break
                except JevUnavailable as exc:
                    # Never convert an unavailable reviewer into permission to move.
                    wait_file = self.output / "jev" / "waiting_provider.json"
                    write_json(
                        wait_file,
                        dict(
                            step_id=self.tick,
                            request_id=packet["request_id"],
                            error=str(exc),
                        ),
                    )
                    if (
                        "HTTP 451" in str(exc)
                        or "HTTP 401" in str(exc)
                        or "HTTP 403" in str(exc)
                    ):
                        resume = wait_file.with_name("retry_provider")
                        while not resume.exists():
                            time.sleep(5)
                        resume.unlink(missing_ok=True)
                    else:
                        time.sleep(30)
            events = [q for q, s in scores.items() if s["review"]]
            record = dict(
                episode_id=self.episode,
                step_id=self.tick,
                request_id=packet["request_id"],
                decision="gpt_review" if events else "wall_pass",
                events=events,
                scores=scores,
            )
            record["progress"] = self.jev.snapshot()
            if "stage_completion" in events and "past_actual_status" not in events:
                # A direction conflict may apply to the outgoing item. Re-audit the
                # same unexecuted candidate under the new one before allowing motion.
                if self.jev.advance(self):
                    self.audit(
                        dict(
                            record,
                            decision="progress_advanced",
                            next_progress=self.jev.snapshot(),
                        )
                    )
                    continue
                record["reason"] = "last_progress_complete"
            self.audit(record)
            if events:
                return self._queue_review(packet, record, "jev_decision")
            prefix = packet["candidate_trajectory"]["prefix_steps"]
            response = approved_response(
                self.request,
                prefix,
                self.jev.stage["goal"],
                scores["candidate_direction"]["top"],
            )
            args = {
                k: v
                for k, v in self.next_call().items()
                if k not in ("tool", "response")
            }
            packet = super().execute_and_propose(**args, response=response)
        return packet

    def reviewed_execute(self, **args):
        pending = self.current_review()
        if (args.get("response") or {}).get("request_id") != pending["request_id"]:
            raise InputError("GPT may decide only the current pending candidate")
        # Preflight rejection retains the same review; consume it only after the physical ACK.
        packet = super().execute_and_propose(**args)
        self.pending_review = None
        self.replan_pending = False
        self.audit(
            dict(
                episode_id=self.episode,
                step_id=self.tick,
                request_id=pending["request_id"],
                decision="gpt_executed",
                mode=args["response"]["mode"],
            )
        )
        return self.route(packet)

    def retry_inference(self, **args):
        if self.phase != "infer":
            raise InputError("Read the pending candidate with wall_review_candidate")
        return self.route(super().infer(**args))

    def new_goal(self, goal, progresses=None, active_progress=1):
        self.current_review()
        if not isinstance(goal, str) or not goal.strip():
            raise InputError("Expected a nonempty goal")
        changed = goal.strip() != self.jev.stage["goal"]
        if not changed and progresses is None:
            return self.current_review()
        process = jev_progress.plan(progresses)
        if type(active_progress) is not int or not 1 <= active_progress <= len(
            process["progresses"]
        ):
            raise InputError("active_progress is outside the replacement plan.")
        if (
            not changed
            and process["progresses"] == self.jev.stage["progresses"]
            and active_progress == self.jev.index + 1
        ):
            return self.current_review()
        pending = self.current_review()
        packet = super().set_subtask(goal.strip()) if changed else pending.copy()
        self.jev.set_stage(self, goal.strip(), process, number=active_progress)
        self.pending_review = None
        self.replan_pending = True
        for key in ("jev_decision", "gpt_takeover_review", "progress_plan"):
            packet.pop(key, None)
        return self.route(packet)

    def begin(self, describe_initial_stage):
        args = {k: v for k, v in self.next_call().items() if k != "tool"}
        packet = self.start(**args)
        self.run.update(
            evaluation_method="wall_jev_progress_gpt",
            gate_policy=jev_progress.VERSION,
            jev_model=self.jev.model,
            jev_history_hz=4,
        )
        write_json(self.output / "run.json", self.run)
        return self.route(packet, initial_planner=describe_initial_stage)
