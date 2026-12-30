"""Private simulator entry point. Sent as source so SSH hosts only need OmniGibson."""

import json
import sys

MARKER = "PRIORA_TERMINAL_Q_V1 "


def capture(evaluator, attempt):
    (state,) = evaluator.instance_eval_states
    (metric,) = (m for m in state.metrics if hasattr(m, "initial_predicate_states"))
    if metric.timesteps <= 0 or state.env_accessor.success:
        return
    # At this point the last action has completed and the policy has
    # reported an error. Never step, synthesize an action or send data to the policy.
    score = metric.aggregate()["q_score"]["final"]
    snapshot = {
        "schema": 1,
        "attempt": attempt,
        "source": "interrupted_state",
        "task": evaluator.cfg.task.name,
        "instance": int(state.instance_id),
        "steps": int(metric.timesteps),
        "sim_success": False,
        "q": float(score),
    }
    print(MARKER + json.dumps(snapshot, allow_nan=False), flush=True)


def with_progress(base, attempt):
    class LocalEvaluator(base):
        def run(self, *args, **kwargs):
            try:
                return super().run(*args, **kwargs)
            except RuntimeError as exc:
                if (
                    str(exc).strip()
                    == "Error in inference server:\nPolicy error. See private log."
                ):
                    try:
                        capture(self, attempt)
                    except Exception as error:  # noqa: BLE001 - preserve the policy exception
                        print(
                            "Could not record terminal Q",
                            type(error).__name__,
                            flush=True,
                        )
                raise

    return LocalEvaluator


if __name__ == "__main__":
    from omnigibson.eval import eval as cli

    cli.BatchedEvaluator = with_progress(cli.BatchedEvaluator, sys.argv.pop(1))
    cli.main()
