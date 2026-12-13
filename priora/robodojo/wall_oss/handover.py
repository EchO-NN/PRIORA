"""Check acknowledged receiver close commands and opening stability at handoff."""
from collections import deque

from .grasp_supervisor import (
    ARMS, STABLE_SAMPLES, commands_close, measurements, opening_instability as _instability,
)

DIRECTIONS = ('off', 'left_to_right', 'right_to_left')


class Handover:
    def __init__(self):
        self.mode = 'off'
        self.samples = {arm: deque(maxlen=STABLE_SAMPLES) for arm in ARMS}
        self.last = None
        self.openings = {}

    def observe(self, observation, episode, step, commands=None):
        """Record only completed controls. A reset or forced hold has no close intent."""
        if self.last == (episode, step):
            return
        continuous = self.last == (episode, step - 1)
        self.last = episode, step
        self.openings = measurements(observation)
        for arm, samples in self.samples.items():
            closing = commands_close((commands or {}).get(arm))
            if not continuous or not closing:
                samples.clear()
            if closing:
                samples.append(self.openings.get(arm))

    def check(self, openings, episode, step):
        if self.mode == 'off':
            return None
        donor, receiver = self.mode.split('_to_')
        current = self.last == (episode, step)
        donor_cmd = self.openings.get(donor) if current else None
        if donor not in openings or openings[donor] <= (donor_cmd if donor_cmd is not None else 0) + 1e-5:
            return None

        # The proposed step is still unexecuted. It cannot prove an earlier grasp.
        readings = list(self.samples[receiver]) if current else []
        if not current:
            issue = 'stale_measurement'
        elif not commands_close(openings.get(receiver)):
            issue = 'receiver_not_commanded_closed'
        elif not readings:
            issue = 'receiver_close_not_executed'
        else:
            issue = _instability(readings)
        if issue is None:
            self.mode = 'off'
            return None
        return dict(reason='receiver_opening_unconfirmed', detail=issue,
                    donor=donor, receiver=receiver, step_id=step,
                    receiver_openings=readings)
