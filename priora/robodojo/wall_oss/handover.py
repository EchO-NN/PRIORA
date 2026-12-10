"""Before donor release, require consecutive measured receiver contact."""
from collections import deque
from .grasp_supervisor import CONFIRM_SAMPLES, FORCE_MIN_N, measurements

DIRECTIONS = ('off', 'left_to_right', 'right_to_left')


class Handover:
    def __init__(self):
        self.mode = 'off'
        self.samples = deque(maxlen=CONFIRM_SAMPLES)
        self.last = None

    def observe(self, observation, episode, step):
        if self.last == (episode, step):
            return
        if self.last != (episode,step-1):
            self.samples.clear()
        self.last = episode,step
        self.samples.append(measurements(observation,episode,step))

    def check(self, openings, episode, step):
        if self.mode == 'off':
            return None
        donor, receiver = self.mode.split('_to_')
        donor_cmd = self.samples[-1].get(donor,(None,None,None))[2] if self.samples else None
        if donor_cmd is not None and openings[donor] <= donor_cmd + 1e-5 and openings[donor] < .5:
            return None
        if donor_cmd is None and openings[donor] <= 0:
            return None
        readings = [sample.get(receiver, (None, None, None)) for sample in self.samples]
        forces = [force for force, _, _ in readings]
        confirmed = all(force is not None and force >= FORCE_MIN_N and
                        command is not None and command < .5 for force, _, command in readings)
        if (self.last == (episode,step) and len(readings)==CONFIRM_SAMPLES
                and openings[receiver]<.5 and confirmed):
            self.mode = 'off'
            return None
        return dict(reason='receiver_contact_unconfirmed',donor=donor,receiver=receiver,
                    step_id=step,receiver_bilateral_force_n=forces)
