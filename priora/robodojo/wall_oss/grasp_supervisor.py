"""Opt-in, per-arm grasp monitoring using acknowledged controls and measured robot signals."""
from collections import deque
import json
import math
from statistics import median
from typing import NamedTuple

ARMS = ('left', 'right')
MODES = ('off', 'left', 'right', 'both')
# Initial noise margins at 25 Hz. Width is summed prismatic travel on the X5.
FORCE_MIN_N = 1.0
FORCE_DROP_N = 1.0
FORCE_DROP_FRACTION = 0.15
STABLE_SAMPLES = 3
STABLE_WIDTH_MM = 0.5
WIDTH_DROP_MM = 2.0
CONFIRM_SAMPLES = 2


def supervision_mode(response):
    mode = response.get('grasp_supervision', 'off')
    if mode not in MODES:
        raise ValueError('grasp_supervision must be off, left, right or both')
    return mode


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


class FingerReading(NamedTuple):
    forces: tuple[float, float] | None = None
    width_mm: float | None = None
    drive_target: float | None = None
    actual_opening: float | None = None

    @property
    def bilateral_force(self):
        return min(self.forces) if self.forces is not None else None


def finger_measurements(observation, episode, step):
    """Keep both fingertip forces for the handoff stability check."""
    payload = observation.get('grasp_feedback_json')
    if payload is None:
        return {}
    try:
        raw = json.loads(str(payload))
    except (TypeError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get('episode_id') != episode or raw.get('step_id') != step:
        return {}
    result = {}
    for arm in ARMS:
        name = arm + '_arm'
        fingers = {f['joint_name']: f.get('resultant_magnitude')
                   for f in raw.get('contact', {}).get('fingers', [])
                   if f.get('arm_name') == name and f.get('status') == 'available'}
        forces = [fingers.get(joint) for joint in ('joint7', 'joint8')]
        pair = tuple(forces) if all(_number(x) and x >= 0 for x in forces) else None
        robot = next((r for r in raw.get('robots', []) if r.get('arm_name') == name), {})
        reading = robot.get('measured_joint_position', {})
        q = reading.get('value') or []
        width = (1000 * sum(q) if reading.get('status') == 'available' and
                 reading.get('units') == ['m', 'm'] and len(q) == 2 and all(map(_number, q)) else None)
        def coordinate(key):
            channel = robot.get(key, {})
            value = channel.get('value') if channel.get('status') == 'available' else None
            return value if _number(value) else None
        result[arm] = FingerReading(pair, width, coordinate('commanded_position_in_command_coordinates'),
                                    coordinate('actual_position_in_command_coordinates'))
    return result


def measurements(observation, episode, step):
    return {arm: (reading.bilateral_force, reading.width_mm, reading.drive_target)
            for arm, reading in finger_measurements(observation, episode, step).items()}


def _force_drop(samples):
    # Discard a lone high contact spike and require two consecutive low readings.
    # The earlier forces can be increasing, decreasing, or oscillating.
    values = list(samples)
    prior = values[:-CONFIRM_SAMPLES]
    if len(prior) < 2:
        return None
    reference = sorted(prior)[-2]
    drop = max(FORCE_DROP_N, FORCE_DROP_FRACTION * reference)
    if reference >= FORCE_MIN_N and reference - max(values[-CONFIRM_SAMPLES:]) >= drop:
        return reference
    return None


def _width_drop(samples):
    # The settled width may end one tick before the two confirmed low readings.
    if len(samples) < STABLE_SAMPLES + CONFIRM_SAMPLES:
        return None
    values = list(samples)
    recent_high = max(values[-CONFIRM_SAMPLES:])
    for edge in (0, 1):
        end = len(values) - CONFIRM_SAMPLES - edge
        if end < STABLE_SAMPLES:
            continue
        baseline = values[end-STABLE_SAMPLES:end]
        reference = median(baseline)
        if max(baseline) - min(baseline) <= STABLE_WIDTH_MM and reference - recent_high >= WIDTH_DROP_MM:
            return reference
    return None


class _Grip:
    def __init__(self):
        window = STABLE_SAMPLES + 1 + CONFIRM_SAMPLES
        self.force = deque(maxlen=4 + CONFIRM_SAMPLES)
        self.width = deque(maxlen=window)
        self.open_width = None
        self.last_request = None
        self.last_actual = None

    def commanded_release(self, request, reading):
        # Compare consecutive policy requests, never the slew-limited motor
        # target. A sustained wide grasp can have a large value in both.
        actual = self.last_actual
        previous = self.last_request if self.last_request is not None else actual
        self.last_request = request
        self.last_actual = reading.actual_opening
        if previous is None:
            return False
        # A higher target still squeezing inward is not a release.
        if request > previous + 1e-5 and (actual is None or request >= actual - 1e-5):
            self.force.clear()
            self.width.clear()
            self.open_width = reading.width_mm
            return True
        if request < previous - 1e-5 and self.force and max(self.force) < FORCE_MIN_N:
            # Closing from an unloaded posture can start after a drive delay.
            self.open_width = self.width[-1] if self.width else reading.width_mm
            self.width.clear()
        return False

    def update(self, force, width):
        for value, history in ((force, self.force), (width, self.width)):
            if value is None:
                history.clear()
            else:
                history.append(value)
        base_force = _force_drop(self.force)
        # After an explicit release, initial delay before the fingers begin
        # closing is not a settled grasp. Require motion off the open position.
        if self.open_width is not None:
            if ((force is not None and force >= FORCE_MIN_N) or
                    (width is not None and self.open_width-width > STABLE_WIDTH_MM)):
                self.open_width = None
            else:
                if width is not None:
                    self.open_width = max(self.open_width, width)
                self.width.clear()
        base_width = _width_drop(self.width)
        reasons = []
        if base_force is not None:
            reasons.append('bilateral_force_drop')
        if base_width is not None:
            reasons.append('narrowed_after_stable')
        if reasons:
            return dict(reasons=reasons, bilateral_force_n=force, reference_force_n=base_force,
                        jaw_travel_sum_mm=width, stable_travel_sum_mm=base_width,
                        recent_bilateral_force_n=list(self.force), recent_jaw_travel_sum_mm=list(self.width))


class GraspSupervisor:
    def __init__(self):
        self.active = {}
        self.previous_step = self.episode = None

    def begin(self, mode, observation, episode, step):
        selected = ARMS if mode == 'both' else (() if mode == 'off' else (mode,))
        # Preserve an uninterrupted monitored hold across adjacent chunks only.
        continuing = self.active if episode == self.episode and step == self.previous_step else {}
        self.episode = episode
        self.active = {arm: continuing.get(arm) for arm in selected}
        self.previous_step = step
        if any(value is None for value in self.active.values()):
            sample = finger_measurements(observation, episode, step)
            for arm in selected:
                if self.active[arm] is None:
                    self.active[arm] = _Grip()
                    reading = sample.get(arm, FingerReading())
                    self.active[arm].last_actual = reading.actual_opening
                    self.active[arm].update(reading.bilateral_force, reading.width_mm)

    def after_step(self, observation, episode, step, openings):
        if not self.active:
            return None
        if episode != self.episode or step != self.previous_step + 1:
            self.episode = episode
            self.active = {arm: _Grip() for arm in self.active}
        sample = finger_measurements(observation, episode, step)
        alarms = {}
        coverage = {}
        for arm in self.active:
            reading = sample.get(arm, FingerReading())
            force, width = reading.bilateral_force, reading.width_mm
            if self.active[arm].commanded_release(openings[arm], reading):
                continue
            coverage[arm] = dict(force=force is not None, width=width is not None)
            alarm = self.active[arm].update(force, width)
            if alarm:
                alarms[arm] = alarm
        self.previous_step = step
        reading = dict(step_id=step, coverage=coverage)
        if alarms:
            reading['alarm'] = dict(episode_id=episode, step_id=step, arms=alarms)
            self.active.clear()  # Recovery starts with a fresh baseline.
        return reading
