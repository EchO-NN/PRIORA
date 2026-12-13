"""Monitor changes in RoboDojo's public opening signal across acknowledged controls."""
from collections import deque
import math
from statistics import median

ARMS = ('left', 'right')
MODES = ('off', 'left', 'right', 'both')
# X5 robot_config.yml: two mirrored prismatic drives, each from -0.010 to 0.044 m.
# Only DIFFERENCES use this scale. The reported control is not a measured jaw gap.
OPENING_SPAN_MM = 2 * (44 - (-10))
STABLE_SAMPLES = 3
STABLE_WIDTH_MM = 0.5
WIDTH_DROP_MM = 2.0
CONFIRM_SAMPLES = 2
# Allow one float32 rounding interval when subtracting normalized readings.
_ROUNDING_MM = OPENING_SPAN_MM * 2**-23


def supervision_mode(response):
    mode = response.get('grasp_supervision', 'off')
    if mode not in MODES:
        raise ValueError('grasp_supervision must be off, left, right or both')
    return mode


def measurements(observation):
    """Normalized opening exposed in state by the public observation manager."""
    states = observation.get('states')
    if states is None or getattr(states, 'shape', (14,)) != (14,) or len(states) != 14:
        return {}
    result = {}
    for arm, i in zip(ARMS, (6, 13)):
        if states[i] is None:
            continue
        value = float(states[i])
        if math.isfinite(value):
            result[arm] = value
    return result


def commands_close(command):
    """Use the same intent convention as WALL gripper_history, never a jaw-size cutoff."""
    return command is not None and 0 <= command < .5


def opening_instability(readings):
    if len(readings) != STABLE_SAMPLES:
        return 'insufficient_samples'
    if any(x is None for x in readings):
        return 'missing_measurement'
    if (max(readings) - min(readings)) * OPENING_SPAN_MM > STABLE_WIDTH_MM + _ROUNDING_MM:
        return 'unstable_width'
    return None


def _width_drop(samples):
    """Three stable closes, at most one transition, then two low readings."""
    values = list(samples)
    if len(values) < STABLE_SAMPLES + CONFIRM_SAMPLES:
        return None
    recent_high = max(values[-CONFIRM_SAMPLES:])
    for transition in (0, 1):
        end = len(values) - CONFIRM_SAMPLES - transition
        if end < STABLE_SAMPLES:
            continue
        window = values[end-STABLE_SAMPLES:end]
        if opening_instability(window) is None:
            reference = median(window)
            if (reference - recent_high) * OPENING_SPAN_MM >= WIDTH_DROP_MM - _ROUNDING_MM:
                return reference
    return None


class _Grip:
    def __init__(self):
        self.width = deque(maxlen=STABLE_SAMPLES + 1 + CONFIRM_SAMPLES)
        self.last_request = self.last_width = self.open_width = None

    def update(self, request, opening, closing):
        if not closing:
            self.width.clear()
        if opening is None or request is None:
            self.width.clear()
            self.last_request = self.last_width = self.open_width = None
            return

        # Track the drive response separately. Open/held controls can explain
        # actuator lag on the next close, but cannot establish a stable grasp.
        previous = self.last_request
        self.last_request = request
        last = self.last_width if self.last_width is not None else opening
        if previous is not None and request > previous + 1e-5 and request >= last - 1e-5:
            self.open_width = opening
            self.last_width = None
            self.width.clear()
            return
        if previous is not None and request < previous - 1e-5:
            self.open_width = last
            self.last_width = None
            self.width.clear()
        if self.open_width is not None:
            if self.open_width - opening <= STABLE_WIDTH_MM / OPENING_SPAN_MM:
                self.open_width = max(self.open_width, opening)
                return
            self.open_width = None
        self.last_width = opening
        if not closing:
            return
        self.width.append(opening)
        baseline = _width_drop(self.width)
        if baseline is not None:
            return dict(reasons=['narrowed_after_stable'], source='official_ee_joint_state',
                        opening=opening, stable_opening=baseline, recent_openings=list(self.width))


class GraspSupervisor:
    def __init__(self):
        self.active = {}
        self.previous_step = self.episode = None

    def begin(self, mode, observation, episode, step):
        selected = ARMS if mode == 'both' else (() if mode == 'off' else (mode,))
        # Preserve an uninterrupted monitored hold across adjacent chunks only.
        continuing = self.active if episode == self.episode and step == self.previous_step else {}
        self.episode = episode
        self.active = {arm: continuing.get(arm) or _Grip() for arm in selected}
        self.previous_step = step

    def after_step(self, observation, episode, step, openings, *, held=()):
        if not self.active:
            return None
        if episode != self.episode or step != self.previous_step + 1:
            self.episode = episode
            self.active = {arm: _Grip() for arm in self.active}
        sample = measurements(observation)
        alarms = {}
        coverage = {}
        for arm, grip in self.active.items():
            command = openings.get(arm)
            opening = sample.get(arm)
            closing = arm not in held and commands_close(command)
            if closing:
                coverage[arm] = dict(width=opening is not None)
            alarm = grip.update(command, opening, closing)
            if alarm:
                alarms[arm] = alarm
        self.previous_step = step
        reading = dict(step_id=step, coverage=coverage)
        if alarms:
            reading['alarm'] = dict(episode_id=episode, step_id=step, arms=alarms)
            self.active.clear()  # Recovery starts with a fresh baseline.
        return reading
