"""Synchronized, read-only comma estimates inside the annotation workspace."""
import queue
import json
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from .comma_log import CommaLog, finite
from .folders import find_log


class RlogPanel(ttk.LabelFrame):
    def __init__(self, parent, meta, original=''):
        super().__init__(parent, text='현재 편집 장면 · 콤마 rlog', width=290)
        self.log, self.state, self.index = None, {}, 0
        self.closed = False
        self.cancel = threading.Event()
        self.queue = queue.Queue()
        self.info = tk.StringVar(value='같은 구간 rlog 확인 중…')
        ttk.Label(self, textvariable=self.info, wraplength=275, justify='left').pack(fill='x', padx=7, pady=7)
        self.canvas = tk.Canvas(self, width=280, height=290, background='#111827', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=6)
        self.canvas.bind('<Configure>', lambda _: draw_bev(self.canvas, self.state))
        ttk.Label(self, text='위에서 본 추정 · 전방 80m / 좌우 15m\n초록: 경로 · 파랑: 차선 · 주황: 도로 경계\n노랑: 모델 선행차 · 실제 정답이 아님', wraplength=275).pack(padx=5, pady=7)
        self.job = None
        source = meta.get('source_path') or original
        self.event_rows = None
        self.event_logs = []
        event = Path(meta.get('source_path','')).parent/'observations.jsonl'
        if meta.get('event_archive_sha256') and event.is_file():
            self.configure(text='현재 편집 장면 · 수신한 콤마 상태')
            self.event_rows = [json.loads(line) for line in event.read_text(encoding='utf-8').splitlines()]
            self.info.set('수신 시점 상태 · 원본 rlog 도착 대기')
            originals=meta.get('original_rlogs',[])
            if originals:
                self.info.set('후보에 연결된 원본 rlog 읽는 중…')
                def load_events():
                    try:
                        result=[]
                        for name in originals:
                            path=event.parent/name
                            result.append(CommaLog(path,str(path.parent/'qcamera.ts'),self.cancel.is_set))
                    except Exception as exc:result=exc
                    if not self.cancel.is_set():self.queue.put(result)
                threading.Thread(target=load_events,daemon=True).start()
                self.job=self.after(50,self.poll)
            return
        path = meta.get('rlog_path')
        if not path or not Path(path).is_file():
            source = meta.get('source_path') or original
            path = find_log(source) if source and Path(source).name == meta['source_name'] else None
        if not path:
            self.info.set('같은 구간 rlog가 없습니다.\n정답 편집은 그대로 사용할 수 있습니다.')
            return
        def load():
            try: result = CommaLog(path, source or meta['source_name'], self.cancel.is_set)
            except Exception as exc: result = exc
            if not self.cancel.is_set(): self.queue.put(result)
        threading.Thread(target=load, daemon=True).start()
        self.job = self.after(50, self.poll)

    def poll(self):
        self.job = None
        if self.closed: return
        try: result = self.queue.get_nowait()
        except queue.Empty:
            self.job = self.after(50, self.poll)
            return
        if isinstance(result, Exception):
            self.info.set(f'rlog 표시 불가: {result}\n정답 편집은 계속할 수 있습니다.')
        else:
            if isinstance(result,list):self.event_logs=result
            else:self.log = result
            self.show(self.index)

    def show(self, source_index):
        self.index = source_index
        if self.event_rows is not None:
            row=self.event_rows[source_index];context=row.get('context',{})
            self.log=None
            for log in self.event_logs:
                state=log.at_frame(row.get('source_frame_id'),row.get('source_timestamp_eof_ns'))
                if state.get('model'):
                    self.log=log;self.state=state;break
            car=context.get('carState',{}).get('value',{})
            if self.log is None:
                self.state={};draw_bev(self.canvas,{})
                self.info.set(f"프레임 {row.get('source_frame_id')} · 차속 {car.get('vEgo',0)*3.6:.1f} km/h\n"
                              f"조향 {car.get('steeringAngleDeg',0):.1f}° · {car.get('gearShifter','?')}\n"
                              '원본 rlog 프레임 연결 대기 · 수신 상태 참고값\n추천은 오탐 확정이 아닙니다.')
                return
        if not self.log: return
        if self.event_rows is None:self.state = self.log.at(source_index)
        car, radar = self.state.get('car'), self.state.get('radar')
        lines = [f"원본 프레임 {source_index} · 센서 {self.state.get('frame_id', '없음')}"]
        lines.append(f"차속 {car['vEgo']*3.6:.1f} km/h · 조향 {car['steeringAngleDeg']:.1f}°" if car else '차속·조향각: 자료 없음')
        for key, label in [('leadOne','선행차 1'), ('leadTwo','선행차 2')]:
            lead = radar.get(key) if radar else None
            lines.append(f"{label}: {lead['dRel']:.1f} m / {lead['vRel']*3.6:+.1f} km/h" if lead and lead['status'] else f'{label}: 유효 추정 없음')
        if not self.state.get('model'): lines.append(self.state.get('reason','현재 프레임의 경로 추정 없음'))
        lines.append(f'해석 불가 {self.log.unknown} · invalid 제외 {self.log.invalid}')
        self.info.set('\n'.join(lines))
        draw_bev(self.canvas, self.state)

    def close(self):
        self.closed = True
        self.cancel.set()
        self.log, self.state = None, {}
        while not self.queue.empty():
            try: self.queue.get_nowait()
            except queue.Empty: break
        if self.job:
            self.after_cancel(self.job)
            self.job = None


def draw_bev(canvas, state):
    canvas.delete('all')
    w, h = max(100, canvas.winfo_width()), max(100, canvas.winfo_height())
    def point(x, y):
        return w/2 + y*w/30, h-25-x*(h-45)/80
    for distance in (0, 20, 40, 60, 80):
        _, y = point(distance, 0)
        canvas.create_line(0, y, w, y, fill='#334155')
        canvas.create_text(25, y-8, text=f'{distance}m', fill='white')
    canvas.create_text(w/2, h-10, text='내 차 · 진행 방향 ↑', fill='white')
    model = state.get('model')
    if not model:
        canvas.create_text(w/2, h/2, text='경로 추정 자료 없음', fill='white')
        return
    def path(data, color, width=2):
        previous = None
        for x, y in zip(data.get('x', []), data.get('y', [])):
            current = point(x, y) if finite(x) and finite(y) and 0 <= x <= 80 and abs(y) <= 15 else None
            if previous and current:
                canvas.create_line(*previous, *current, fill=color, width=width)
            previous = current
    for lane, probability in zip(model['laneLines'], model['laneLineProbs']):
        if probability >= .2:
            path(lane, '#60a5fa')
    for edge in model['roadEdges']:
        path(edge, '#fb923c')
    path(model['position'], '#34d399', 3)
    # Only the current-time hypothesis; future leads are not additional vehicles.
    for lead in model['leadsV3']:
        if lead.get('probTime', 0) != 0 or lead.get('prob', 0) < .5 or not lead.get('x') or not lead.get('y'):
            continue
        x, y = lead['x'][0], lead['y'][0]
        if finite(x) and finite(y) and 0 <= x <= 80 and abs(y) <= 15:
            px, py = point(x, y)
            canvas.create_oval(px-5, py-5, px+5, py+5, fill='#fde047')
            canvas.create_text(px+8, py, anchor='w', text=f"{x:.1f}m {lead['prob']:.0%}", fill='#fde047')
