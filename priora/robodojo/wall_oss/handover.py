"""Require stable measured receiver contact and jaw spacing before release."""
from collections import deque

from .grasp_supervisor import (
    FORCE_DROP_FRACTION, FORCE_MIN_N, STABLE_SAMPLES, STABLE_WIDTH_MM,
    FingerReading, finger_measurements,
)

DIRECTIONS = ('off', 'left_to_right', 'right_to_left')


def _instability(readings):
    if len(readings) != STABLE_SAMPLES:
        return 'insufficient_samples'
    if any(r.forces is None or r.width_mm is None for r in readings):
        return 'missing_measurement'
    for finger in zip(*(r.forces for r in readings)):
        if min(finger) < FORCE_MIN_N:
            return 'insufficient_contact'
        if max(finger) - min(finger) > FORCE_DROP_FRACTION * max(finger):
            return 'unstable_force'
    widths = [r.width_mm for r in readings]
    if max(widths) - min(widths) > STABLE_WIDTH_MM:
        return 'unstable_width'
    return None


class Handover:
    def __init__(self):
        self.mode = 'off'
        self.samples = deque(maxlen=STABLE_SAMPLES)
        self.last = None

    def observe(self, observation, episode, step):
        if self.last == (episode, step):
            return
        if self.last != (episode, step - 1):
            self.samples.clear()
        self.last = episode, step
        self.samples.append(finger_measurements(observation, episode, step))

    def check(self, openings, episode, step):
        if self.mode == 'off':
            return None
        donor, receiver = self.mode.split('_to_')
        current = self.last == (episode, step)
        donor_cmd = self.samples[-1].get(donor, FingerReading()).drive_target if current and self.samples else None
        if openings[donor] <= (donor_cmd if donor_cmd is not None else 0) + 1e-5:
            return None

        # Motor targets are rate-limited relative to the actual jaw position.
        # A wide object can keep them high even during sustained closure.
        readings = [sample.get(receiver, FingerReading()) for sample in self.samples]
        issue = _instability(readings) if current else 'stale_measurement'
        if issue is None:
            self.mode = 'off'
            return None
        return dict(reason='receiver_contact_unconfirmed', detail=issue,
                    donor=donor, receiver=receiver, step_id=step,
                    receiver_bilateral_force_n=[r.bilateral_force for r in readings],
                    receiver_finger_forces_n=[r.forces for r in readings],
                    receiver_width_mm=[r.width_mm for r in readings])
