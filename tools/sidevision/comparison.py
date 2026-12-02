"""Two synchronized native windows: recorded comma estimates and YOLO detections."""
import json
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .comma_log import CommaLog, check_pair, finite


class Comparison:
    def __init__(self, parent, directory, log_path):
        from .runtime import configure_runtime
        configure_runtime()
        import cv2
        from PIL import Image, ImageTk, ImageDraw
        self.cv2, self.Image, self.ImageTk, self.ImageDraw = cv2, Image, ImageTk, ImageDraw
        directory = Path(directory)
        if json.loads((directory/'status.json').read_text(encoding='utf-8'))['state'] != 'complete':
            raise ValueError('완료된 영상 분석 결과를 선택하세요.')
        self.meta = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
        check_pair(self.meta.get('source_path') or self.meta['source_name'], log_path)
        self.frames = [r for line in (directory/'detections.jsonl').read_text(encoding='utf-8').splitlines()
                       if (r := json.loads(line))['type'] == 'frame']
        if not self.frames or len(self.frames) != self.meta['frames']:
            raise ValueError('분석 프레임 기록이 잘못되었습니다.')
        self.cap = cv2.VideoCapture(str(directory/'preview.mp4'))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError('비교용 preview.mp4를 열 수 없습니다.')
        self.index, self.playing, self.closed, self.log = 0, False, False, None
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.photos = []
        self.job = None
        self.left, self.right = tk.Toplevel(parent), tk.Toplevel(parent)
        width = max(400, (parent.winfo_screenwidth()-40)//2)
        height = min(900, parent.winfo_screenheight()-90)
        self.left.title('Sidevision · 콤마 rlog')
        self.right.title('Sidevision · YOLO 분석 결과')
        self.left.geometry(f'{width}x{height}+0+20')
        self.right.geometry(f'{width}x{height}+{width}+20')
        self.canvases = []
        for window, title in [(self.left, '콤마 영상 · rlog 차량 / 경로 추정'),
                              (self.right, '같은 영상 · YOLO 검출 상자')]:
            ttk.Label(window, text=title, font=('', 14)).pack(pady=6)
            canvas = tk.Canvas(window, height=260, bg='#111827', highlightthickness=0)
            canvas.pack(fill='x', padx=8)
            self.canvases.append(canvas)
            window.protocol('WM_DELETE_WINDOW', self.close)
        self.time = tk.StringVar(value='rlog를 읽는 중…')
        self.info = tk.StringVar()
        ttk.Label(self.left, textvariable=self.time).pack()
        self.slider = ttk.Scale(self.left, from_=0, to=len(self.frames)-1, command=self.seek)
        self.slider.pack(fill='x', padx=8)
        controls = ttk.Frame(self.left); controls.pack()
        ttk.Button(controls, text='◀ 이전', command=lambda: self.step(-1)).pack(side='left')
        ttk.Button(controls, text='재생 / 일시정지', command=self.toggle).pack(side='left')
        ttk.Button(controls, text='다음 ▶', command=lambda: self.step(1)).pack(side='left')
        ttk.Label(self.left, textvariable=self.info, justify='left').pack(anchor='w', padx=8)
        self.bev = tk.Canvas(self.left, bg='#111827', height=260, highlightthickness=0)
        self.bev.pack(fill='both', expand=True, padx=8, pady=5)
        self.bev.bind('<Configure>', lambda _: self.draw_bev())
        ttk.Label(self.left, text='위에서 본 추정값 · 초록 경로 / 파랑 차선 / 주황 도로 경계\n노랑: 모델 선행차 위치 (상자가 아님) · 영상 위 투영은 하지 않음').pack(pady=5)
        self.objects = tk.Text(self.right, height=12, wrap='word', state='disabled')
        self.objects.pack(fill='both', expand=True, padx=8, pady=8)
        ttk.Label(self.right, text='저장된 모델 출력 비교 · 정답 편집과 별개 · 차량 제어 없음').pack(pady=6)
        self.left.after(50, self.poll)
        def load():
            try:
                self.events.put(CommaLog(log_path, self.meta.get('source_path') or self.meta['source_name'], self.cancel.is_set))
            except Exception as exc:
                self.events.put(exc)
        threading.Thread(target=load, daemon=True).start()

    def poll(self):
        if self.closed:
            return
        try:
            result = self.events.get_nowait()
        except queue.Empty:
            self.left.after(50, self.poll)
            return
        if isinstance(result, Exception):
            self.time.set(f'rlog 읽기 실패: {result}')
            return
        self.log = result
        self.show(0)

    def seek(self, value):
        if not getattr(self, '_setting', False):
            self.pause()
            self.show(round(float(value)))

    def step(self, delta):
        self.pause()
        self.show(self.index + delta)

    def pause(self):
        self.playing = False
        if self.job:
            self.left.after_cancel(self.job)
            self.job = None

    def toggle(self):
        if self.playing:
            self.pause()
        elif self.log:
            if self.index == len(self.frames)-1:
                self.show(0)
            self.playing = True
            self.tick()

    def tick(self):
        self.job = None
        if self.closed or not self.playing:
            return
        if self.index >= len(self.frames)-1:
            self.pause()
            return
        delay = max(1, round((self.frames[self.index+1]['source_time_s'] - self.frames[self.index]['source_time_s'])*1000))
        self.show(self.index+1)
        if self.playing:
            self.job = self.left.after(delay, self.tick)

    def show(self, index):
        if self.closed or not self.log:
            return
        index = max(0, min(len(self.frames)-1, index))
        if round(self.cap.get(self.cv2.CAP_PROP_POS_FRAMES)) != index:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.cap.read()
        if not ok:
            self.pause()
            self.time.set('영상 프레임을 읽지 못했습니다. 두 창 모두 재생 중단.')
            return
        self.index = index
        row = self.frames[index]
        self.state = self.log.at(row['index'])
        picture = self.Image.fromarray(self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB))
        right = picture.copy()
        draw = self.ImageDraw.Draw(right)
        for det in row['detections']:
            draw.rectangle(det['box'], outline='#35ef89', width=2)
            draw.text(tuple(det['box'][:2]), f"{det['label']} {det['confidence']:.2f}", fill='#35ef89')
        self.photos = []
        for canvas, frame in zip(self.canvases, [picture, right]):
            frame.thumbnail((max(100, canvas.winfo_width()), 260))
            photo = self.ImageTk.PhotoImage(frame)
            self.photos.append(photo)
            canvas.delete('all')
            canvas.create_image(canvas.winfo_width()/2, 130, image=photo)
        self._setting = True
        self.slider.set(index)
        self._setting = False
        self.time.set(f"{row['source_time_s']:.2f}초 · 원본 프레임 {row['index']} · 센서 ID {self.state.get('frame_id', '없음')}")
        car = self.state.get('car')
        lines = [f"차속 {car['vEgo']*3.6:.1f} km/h · 조향각 {car['steeringAngleDeg']:.1f}°" if car else '차속 / 조향각: 해당 시점 자료 없음']
        radar = self.state.get('radar')
        for key, label in [('leadOne', '선행차 1'), ('leadTwo', '선행차 2')]:
            lead = radar.get(key) if radar else None
            lines.append(f"{label}: 거리 {lead['dRel']:.1f} m · 상대속도 {lead['vRel']*3.6:+.1f} km/h"
                         if lead and lead['status'] else f'{label}: 유효 추정 없음')
        model = self.state.get('model')
        lines.append('모델 경로·차선: 아래 도식' if model else self.state.get('reason', '이 프레임의 모델 추정 없음'))
        lines.append(f'해석 불가 메시지 {self.log.unknown} · invalid 제외 {self.log.invalid}')
        self.info.set('\n'.join(lines))
        self.objects.configure(state='normal')
        self.objects.delete('1.0', 'end')
        self.objects.insert('end', f"{row['source_time_s']:.2f}초 · 원본 프레임 {row['index']}\n검출 {len(row['detections'])}개\n\n" + '\n'.join(
            f"ID {d.get('track_id','-')} · {d['label']} · {d['confidence']:.1%}" for d in row['detections']))
        self.objects.configure(state='disabled')
        self.draw_bev()

    def draw_bev(self):
        canvas = self.bev
        canvas.delete('all')
        w, h = max(100, canvas.winfo_width()), max(100, canvas.winfo_height())
        def point(x, y):
            return w/2 + y*w/30, h-25-x*(h-45)/80
        for distance in (0, 20, 40, 60, 80):
            _, y = point(distance, 0)
            canvas.create_line(0, y, w, y, fill='#334155')
            canvas.create_text(25, y-8, text=f'{distance}m', fill='white')
        canvas.create_text(w/2, h-10, text='내 차 · 진행 방향 ↑', fill='white')
        model = getattr(self, 'state', {}).get('model')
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

    def close(self):
        if self.closed:
            return
        self.pause()
        self.closed = True
        self.cancel.set()
        self.cap.release()
        self.left.destroy()
        self.right.destroy()
