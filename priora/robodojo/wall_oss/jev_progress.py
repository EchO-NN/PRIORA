"""Jev supervision for one observable object/action within a GPT-planned WALL subtask."""
import math
from PIL import Image

from ..io import InputError, write_json
from ..skill.image_preview import encode_jpeg
from .jev_gate import EVENTS, QUESTIONS, OfficialJev

VERSION = 'chunk16_progress_4hz_v2'
FIELDS = ('object', 'action', 'done_when')
ITEMS_SCHEMA = dict(type='array', minItems=1, items=dict(type='object', additionalProperties=False,
    properties={k:dict(type='string') for k in FIELDS}, required=list(FIELDS)))
PLAN_GUIDE = ('Write the ordered progress plan for this subtask in Chinese. Each item names one identifiable '
              'object or visible reference, one meaningful interaction goal, and its visible completion cue. '
              'WALL normally executes 16 control steps before the next review. Group the motions serving the '
              'same outcome: for picking, approach, close and lift can form one item ending when the object '
              'visibly lifts with the gripper; for placing, carry, lower and release can form one item ending '
              'when the object rests at the named destination. Use task-appropriate outcomes. Keep a short '
              'action separate if its result matters by itself, e.g. pressing one specified button in order. '
              'An item may span several chunks. Split at a change of object, destination or independently '
              'observable task outcome. Preserve required order; when order is free choose a feasible strategy. '
              'Refer to a later-revealed identity by its observable role. Do not invent extra movements or conditions.')
RULE = ('WALL receives the current subtask. Jev screens only the active progress item. Python advances on '
        'observed completion and requests a new subtask when the list ends. During review, inspect the current '
        'WALL candidate. If Jev was wrong, approve the candidate with robodojo_execute mode student. '
        'If WALL offers a valid different strategy, replace the entire ordered plan with wall_set_subtask, '
        'then approve that candidate if suitable. For a correction keep the current goal and progress by default; '
        'use wall_set_subtask before execution only to update the progress/plan or change the subtask. '
        'A goal change obtains a fresh WALL candidate. After edits and EEF corrections you retain review until '
        'you release an unmodified WALL chunk. Each tool returns a receipt and attaches its evidence. '+PLAN_GUIDE)


def plan(items):
    if not isinstance(items,list) or not items:
        raise InputError('Supply the full, nonempty list of ordered progress items.')
    result=[]
    for item in items:
        if not isinstance(item,dict) or set(item)!=set(FIELDS) or not all(
                isinstance(item[k],str) and item[k].strip() for k in FIELDS):
            raise InputError('Each progress needs object, action and done_when as nonempty strings.')
        result.append({k:item[k].strip() for k in FIELDS})
    return dict(progresses=result)


def question(instructions, criteria):
    return dict(type='choice', instructions=instructions, criteria=criteria)


CONFLICT = dict(consistent='与本项的实际状态及动作相容，或正在合理准备、纠偏。',
                conflict='图中可确认与本项发生具体矛盾。',unseen='现有观测不足以确定。')


class ProgressJev(OfficialJev):
    questions = {
        'candidate_direction':question('用本项实际历史和当前图定位这一个对象，再判断候选接触、作用或释放的位置是否对准它及本动作要求的目的地。仅仅路过、接近或没到终点都不足以判错。',QUESTIONS['candidate_direction']['criteria']),
        'operation':question('跟踪本项对象与夹爪的关系，看候选预期会对它实施什么操作，是否违反这一个动作的要求。夹爪向上不一定带动物体向上。',CONFLICT),
        'precondition':question('从本项起点到现在，真实画面是否已否定执行候选所需的前提？命令合拢不能证明拿稳。允许为本项建立前提、接近和纠偏。',CONFLICT),
        'past_actual_status':question('只看本项真实执行历史与当前实拍，逐帧观察这个对象。是否可见本动作已经失败且最新变化尚未纠正？尚未完成或刚刚开始本身不构成失败。',QUESTIONS['past_actual_status']['criteria']),
        'stage_completion':question('只判断这个对象的这一个动作是否满足列出的可见完成条件。需要运动证据时检查真实时序。若线索不足选不确定。',dict(done='真实观测已满足当前一项的可见完成条件。',not_done='可见这项尚未完成或正在推进。',unknown='判断本项完成的证据不足。')),
    }
    events = dict(EVENTS,operation='conflict',precondition='conflict')

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.revision=0
        self.index=0
        self.frames=[]

    def active_progress(self):
        return self.stage['progresses'][self.index]

    def snapshot(self):
        return dict(plan_revision=self.revision, number=self.index+1, total=len(self.stage['progresses']),
                    start_step=self.goal_start, item=self.active_progress())

    def assess(self, rollout, packet):
        marker = self.directory/'assessing.json'
        write_json(marker, dict(request_id=packet['request_id'], step=rollout.tick, progress=self.snapshot()))
        try:
            return super().assess(rollout, packet)
        finally:
            marker.unlink(missing_ok=True)

    def _start_window(self,rollout):
        self.goal_start=rollout.tick
        self.dt=rollout.meta['control_dt']
        if not math.isfinite(self.dt) or not 0<self.dt<=.25:
            raise ValueError('4 Hz progress history requires a finite control period <= 0.25 s')
        self.frames=[dict(camera='cam_high',path=str(rollout.observation_path.parent/'cam_high.png'),
                          step_id=rollout.tick,simulation_time_s=rollout.tick*self.dt)]
        self.frame_dir=self.directory/'progress_history'/f'r{self.revision:03}_p{self.index+1:03}_{rollout.tick}'
        self.frame_dir.mkdir(parents=True,exist_ok=True)
        self._index_frames()

    def _index_frames(self):
        write_json(self.frame_dir/'index.json',dict(hz=4,start_step=self.goal_start,images=self.frames))

    def _save_stage(self):
        write_json(self.directory/'current_stage.json',dict(**self.stage,**self.snapshot(),
                   history_hz=4, possible_process_source='gpt'))

    def set_stage(self,rollout,goal,process,*,number=1):
        steps=plan(process['progresses'])
        if type(number) is not int or not 1<=number<=len(steps['progresses']):
            raise InputError('active_progress must index the supplied plan (starting at 1).')
        same_goal=self.stage is not None and goal==self.stage['goal']
        keep_window=(same_goal and number==self.index+1 and
                     self.active_progress()==steps['progresses'][number-1])
        self.revision+=1
        self.index=number-1
        self.stage=dict(goal=goal,**steps,plan_version=VERSION)
        if not keep_window:
            self._start_window(rollout)
        self._save_stage()
        write_json(self.directory/f'plan_{self.revision:03}.json',dict(**self.stage,**self.snapshot(),
            registered_step=rollout.tick,retained_window=keep_window))

    def advance(self,rollout):
        if self.index+1>=len(self.stage['progresses']):
            return False
        self.index+=1
        self._start_window(rollout)
        self._save_stage()
        return True

    def next_sample(self):
        return self.goal_start+int(math.floor(len(self.frames)/ (4*self.dt)+.5))

    def observe_frames(self,frames):
        # wall_history already contains every actually executed control image.
        # An inference retry can redeliver the same frames.
        if self.stage is None:
            return
        count=len(self.frames)
        for frame in frames:
            tick=frame['sim_frame']
            expected=self.next_sample()
            if tick<expected:
                continue
            if tick!=expected:
                raise RuntimeError(f'Missing actual progress frame at {expected}, received {tick}')
            path=self.frame_dir/f'{tick:08}.jpg'
            path.write_bytes(encode_jpeg(Image.fromarray(frame['face_view'])))
            self.frames.append(dict(camera='cam_high',path=str(path),step_id=tick,
                                    simulation_time_s=round(tick*self.dt,9)))
        if len(self.frames)!=count:
            self._index_frames()

    def history_for(self,rollout):
        if self.next_sample()<=rollout.tick:
            raise RuntimeError('Progress history does not cover the current observation')
        return [row for row in self.frames if row['step_id']<rollout.tick]

    def evidence_directory(self,request_id):
        return self.directory/request_id/f'r{self.revision:03}_p{self.index+1:03}'
