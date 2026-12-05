"""Bounded normal-driving and driver-input examples. None are automatic error labels."""
import math
from .perception_summary import SCHEMA

class ResearchSampler:
    def __init__(self,enabled=False,period=300.):
        self.enabled=enabled;self.period=period;self.reset()
    def reset(self):
        self.key=None;self.last=None;self.next_normal=None;self.next_input=0.
    def update(self,row):
        if not self.enabled:return []
        t=row.get('received_monotonic_s');fid=row.get('source_frame_id')
        if not isinstance(t,(int,float)) or not math.isfinite(t):self.reset();return []
        shadow=row.get('trial_capture',row.get('shadow_decision',{}));packet=shadow.get('source_context',{})
        summary=row.get('perception_features') or {}
        values=summary.get('values')
        if (shadow.get('vehicle_control_enabled') is not False or packet.get('vehicle_control_enabled') is not False
            or packet.get('available') is not True or type(fid) is not int or packet.get('frame_id')!=fid
            or not row.get('route_id') or packet.get('route_id')!=row['route_id']
            or summary.get('schema')!=SCHEMA or summary.get('available') is not True
            or summary.get('vehicle_control_enabled') is not False
            or not isinstance(values,list) or len(values)!=164
            or not all(type(v) in (int,float) and math.isfinite(v) for v in values)):
            self.last=None;return []
        car=packet.get('state',{}).get('car',{});speed=car.get('vEgo')
        if not isinstance(speed,(int,float)) or not math.isfinite(speed) or speed<3:self.last=None;return []
        key=(row['session'],row['route_id'],packet.get('epoch'))
        if key!=self.key:
            self.reset();self.key=key
        signals={k:car[k] for k in ('brakePressed','gasPressed','steeringPressed') if type(car.get(k)) is bool}
        previous=self.last
        if previous and (t<=previous[1] or fid<=previous[2]):
            self.reset();return []
        if previous and t-previous[1]>1.:
            # Missing frames cannot establish an input edge. They do not cancel
            # periodic reference sampling, which would starve on a busy GPU.
            previous=None
        if self.next_normal is None:self.next_normal=t+10.
        reasons=[]
        if previous and t>=self.next_input and any(value and previous[3].get(k) is False for k,value in signals.items()):
            reasons.append('research_driver_input_context');self.next_input=t+60.
        if t>=self.next_normal:
            reasons.append('research_normal_reference');self.next_normal=t+self.period
        self.last=(key,t,fid,signals)
        return reasons
