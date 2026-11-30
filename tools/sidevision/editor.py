"""Native annotation workspace: no browser or JSON hand-off required."""
import copy
import json
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .dataset import CLASSES, export_dataset, validate_annotations
from .annotations import model_annotation, restore_policy, included_frames, is_included
from .candidates import suggest_candidates
from .core import iou

LABELS = ['사람', '자전거', '자동차', '오토바이', '버스', '트럭']


class Editor(tk.Toplevel):
    def __init__(self, parent, directory, original=''):
        from .runtime import configure_runtime
        configure_runtime()
        import cv2
        from PIL import Image, ImageTk
        directory = Path(directory)
        status = json.loads((directory / 'status.json').read_text(encoding='utf-8'))
        if status['state'] != 'complete':
            raise ValueError('분석 완료 후 정답 편집을 열 수 있습니다.')
        self.meta = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
        self.frames = [r for line in (directory / 'detections.jsonl').read_text(encoding='utf-8').splitlines()
                       if (r := json.loads(line))['type'] == 'frame']
        if not self.frames or len(self.frames) != self.meta['frames']:
            raise ValueError('분석 프레임 기록이 잘못되었습니다.')
        cap = cv2.VideoCapture(str(directory / 'preview.mp4'))
        if not cap.isOpened():
            cap.release()
            raise ValueError('preview.mp4를 열 수 없습니다.')
        super().__init__(parent)
        self.cv2, self.Image, self.ImageTk, self.cap = cv2, Image, ImageTk, cap
        self.directory = directory
        self.annotations, self.index, self.selected = {}, 0, None
        self.dirty, self.busy, self.playing = False, False, False
        self.drag, self.photo, self.picture = None, None, None
        self.play_job = None
        self.autosave_job = None
        self.store = None
        self.restore_backup = None
        self.candidates = None
        self.candidate_focus = None
        self.dismissed_candidates = set()
        self.candidate_window = None
        self.include_low_candidates = tk.BooleanVar(value=False)
        self.events = queue.Queue()
        self.title('Sidevision · 정답 편집 / 학습 자료')
        self.geometry(f'{min(1280, self.winfo_screenwidth()-60)}x{min(800, self.winfo_screenheight()-100)}+20+20')
        self.minsize(960, 700)
        ttk.Label(self, text='영상에서 장면 선택 → 상자 수정 (자동 저장·학습 포함) → 학습 자료 생성', font=('', 15)).pack(pady=8)
        ttk.Label(self, text=f'{directory.name} · {self.meta["source_name"]}').pack()
        body = ttk.Frame(self); body.pack(fill='both', expand=True, padx=10, pady=8)
        left = ttk.Frame(body); left.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(body, width=330); right.pack(side='right', fill='y', padx=10)
        self.canvas = tk.Canvas(left, background='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.position = tk.StringVar()
        ttk.Label(left, textvariable=self.position).pack()
        self.slider = ttk.Scale(left, from_=0, to=len(self.frames)-1, command=self.seek_slider)
        self.slider.pack(fill='x')
        nav = ttk.Frame(left); nav.pack()
        for label, command in [('이전', lambda: self.show(self.index-1)), ('재생 / 정지', self.toggle_play), ('다음', lambda: self.show(self.index+1)), ('이 장면 편집', self.edit)]:
            ttk.Button(nav, text=label, command=command).pack(side='left', padx=3)
        ttk.Button(nav, text='수정 후보 추천', command=self.open_candidates).pack(side='left', padx=3)
        ttk.Button(nav, text='다음 수정 후보', command=self.next_candidate).pack(side='left', padx=3)
        ttk.Label(right, text='정답 상자 · 목록에서 선택').pack(anchor='w')
        self.boxes = tk.Listbox(right, height=7, exportselection=False)
        self.boxes.pack(fill='x'); self.boxes.bind('<<ListboxSelect>>', self.select_box)
        self.kind = ttk.Combobox(right, values=LABELS, state='readonly'); self.kind.current(2); self.kind.pack(fill='x', pady=6)
        self.mode = ttk.Combobox(right, values=['드래그하여 추가', '선택 상자 다시 그리기'], state='readonly'); self.mode.current(0); self.mode.pack(fill='x')
        self.coords = [tk.StringVar() for _ in range(4)]
        grid = ttk.Frame(right); grid.pack(fill='x', pady=6)
        for i, (label, value) in enumerate(zip(['x1', 'y1', 'x2', 'y2'], self.coords)):
            ttk.Label(grid, text=label).grid(row=i//2, column=(i%2)*2)
            ttk.Entry(grid, textvariable=value, width=10).grid(row=i//2, column=(i%2)*2+1, padx=3)
        ttk.Button(right, text='좌표·종류 적용', command=self.apply_box).pack(fill='x')
        ttk.Button(right, text='선택 상자 삭제', command=self.delete_box).pack(fill='x', pady=4)
        self.reviewed = tk.BooleanVar()
        ttk.Checkbutton(right, text='이 장면을 학습에 포함', variable=self.reviewed, command=self.review).pack(anchor='w', pady=5)
        self.include_untouched = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text='손대지 않은 장면도 학습에 포함', variable=self.include_untouched, command=self.policy_changed).pack(anchor='w')
        self.policy_text = tk.StringVar()
        ttk.Label(right, textvariable=self.policy_text).pack(anchor='w')
        ttk.Label(right, text='메모 (오탐 / 누락 / 수정 내용)').pack(anchor='w')
        self.note = tk.StringVar(); self.note.trace_add('write', self.note_changed)
        ttk.Entry(right, textvariable=self.note).pack(fill='x')
        self.saved = ttk.Combobox(right, state='readonly'); self.saved.pack(fill='x', pady=8)
        self.saved.bind('<<ComboboxSelected>>', self.jump_saved)
        ttk.Button(right, text='현재 장면 제외', command=self.remove_frame).pack(fill='x')
        ttk.Label(right, text='편집하려면 이 장면 편집을 누르세요.\n영상 위 드래그로 상자를 추가합니다.\n종류·좌표는 적용 버튼으로 확정합니다.').pack(anchor='w', pady=8)
        toolbar = ttk.Frame(self); toolbar.pack(fill='x', padx=10)
        ttk.Button(toolbar, text='편집 저장', command=self.save).pack(side='left', padx=3)
        ttk.Button(toolbar, text='편집 불러오기', command=self.load).pack(side='left', padx=3)
        self.save_status = tk.StringVar(value='자동 저장 준비 중')
        ttk.Label(toolbar, textvariable=self.save_status).pack(side='right', padx=8)
        self.split = ttk.Combobox(toolbar, values=['train', 'val', 'test'], state='readonly', width=8); self.split.current(0); self.split.pack(side='left', padx=8)
        ttk.Button(toolbar, text='포함 장면으로 학습 자료 생성', command=self.export).pack(side='left')
        ttk.Label(toolbar, text='train 학습 / val 검증 / test 최종 시험').pack(side='left', padx=8)
        source_row = ttk.Frame(self); source_row.pack(fill='x', padx=10, pady=6)
        ttk.Label(source_row, text='분석한 원본').pack(side='left')
        self.source = tk.StringVar(value=original)
        ttk.Entry(source_row, textvariable=self.source).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(source_row, text='파일 선택', command=lambda: self.source.set(filedialog.askopenfilename(parent=self) or self.source.get())).pack(side='left')
        ttk.Button(source_row, text='이미지 폴더', command=lambda: self.source.set(filedialog.askdirectory(parent=self) or self.source.get())).pack(side='left')
        self.message = tk.StringVar(value='모델 재학습 전, 사람이 정답을 확인하는 단계입니다. 같은 주행은 하나의 분할로 유지하세요.')
        ttk.Label(self, textvariable=self.message, wraplength=1200).pack(fill='x', padx=10, pady=8)
        self.canvas.bind('<Configure>', lambda e: self.render())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.motion)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        self.protocol('WM_DELETE_WINDOW', self.close)
        try:
            from .autosave import DraftStore
            self.store = DraftStore(directory / 'annotations-autosave.sqlite3')
            if self.store.document is not None:
                self.validate_document(self.store.document)
                self.annotations, include = restore_policy(self.store.document, self.frames)
                self.include_untouched.set(include)
                self.dismissed_candidates = set(self.store.document.get('dismissed_candidates', []))
                self.restore_backup = copy.deepcopy(self.store.document)
                self.save_status.set(f'자동 복원 완료 · {len(self.annotations)}장')
            else:
                self.save_status.set('자동 저장 켜짐')
        except Exception as e:
            if self.store: self.store.close()
            self.store = None
            self.save_status.set('자동 저장 사용 불가 · 수동 저장 필요')
            messagebox.showerror('자동 저장 확인 필요',str(e),parent=self)
        self.show(0)
        self.poll_job = self.after(100, self.poll)

    def frame(self):
        return self.frames[self.index]

    def active(self):
        return self.annotations.get(self.frame()['index'])

    def seek_slider(self, value):
        index = round(float(value))
        if index != self.index:
            self.show(index)

    def show(self, index):
        self.playing = False
        if self.play_job is not None:
            self.after_cancel(self.play_job); self.play_job=None
        self.drag = None
        self.candidate_focus = None
        index = max(0, min(len(self.frames)-1, int(index)))
        self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.cap.read()
        if not ok:
            self.message.set('미리보기 프레임을 읽지 못했습니다. 다른 장면을 선택하세요.')
            return
        self.index = index; self.selected = None
        f = self.frame()
        image = image[:f['height'], :f['width']]
        self.picture = self.Image.fromarray(self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB))
        self.slider.set(index)
        self.position.set(f"{index+1}/{len(self.frames)} · 원본 {f['source_time_s']:.3f}초 · 프레임 {f['index']}")
        self.refresh()

    def toggle_play(self):
        self.playing = not self.playing
        if self.play_job is not None:
            self.after_cancel(self.play_job); self.play_job=None
        if self.playing: self.play_job=self.after(1, self.tick)

    def tick(self):
        self.play_job=None
        if not self.playing: return
        if self.index >= len(self.frames)-1:
            self.playing = False; return
        self.show(self.index+1)
        self.playing = True
        self.play_job=self.after(max(10, round(1000/self.meta['preview_fps'])), self.tick)

    def edit(self):
        self.playing = False
        f = self.frame()
        if not self.active():
            self.annotations[f['index']] = model_annotation(f)
            self.active()['reviewed'] = self.include_untouched.get()
            self.dirty = True
            self.autosave()
        self.message.set('편집 중: 드래그로 상자 추가 / 목록 선택 후 종류·좌표 수정')
        self.refresh()

    def refresh(self):
        a = self.active()
        self.boxes.delete(0, 'end')
        for i,b in enumerate(a['boxes'] if a else []):
            self.boxes.insert('end', f"{i+1}. {LABELS[list(CLASSES).index(b['class_id'])]} · {', '.join(f'{v:.1f}' for v in b['box'])}")
        self.reviewed.set(is_included(a, self.include_untouched.get()))
        self.note.set(a.get('note','') if a else '')
        self.saved_indices = sorted(self.annotations)
        self.saved['values'] = [f"{i}번 · {'학습 포함' if is_included(self.annotations[i],self.include_untouched.get()) else '제외'}" for i in self.saved_indices]
        self.saved.set(f'개별 설정 {len(self.annotations)}장')
        total = sum(is_included(a,self.include_untouched.get()) for a in self.annotations.values())
        untouched = len(self.frames)-len(self.annotations)
        if self.include_untouched.get(): total += untouched
        self.policy_text.set(f'학습 포함 {total}/{len(self.frames)}장 · 미수정은 모델 초안')
        if self.selected is not None and a and self.selected < len(a['boxes']):
            self.boxes.selection_set(self.selected)
            self.select_box()
        else:
            for v in self.coords: v.set('')
        self.render()

    def render(self):
        if self.picture is None: return
        w,h = self.picture.size
        scale = min(max(1,self.canvas.winfo_width())/w, max(1,self.canvas.winfo_height())/h)
        dw,dh = max(1,round(w*scale)),max(1,round(h*scale))
        self.transform = ((self.canvas.winfo_width()-dw)/2, (self.canvas.winfo_height()-dh)/2, dw/w, dh/h)
        x,y,sx,sy = self.transform
        self.photo = self.ImageTk.PhotoImage(self.picture.resize((dw,dh)))
        self.canvas.delete('all'); self.canvas.create_image(x,y,image=self.photo,anchor='nw')
        a = self.active()
        for i,b in enumerate(a['boxes'] if a else self.frame()['detections']):
            x1,y1,x2,y2 = b['box']; color = '#fbbf24' if i==self.selected else '#a78bfa' if a else '#5eead4'
            if self.candidate_focus and iou(b['box'], self.candidate_focus['box']) > .95:
                color = '#ff8c42'
            self.canvas.create_rectangle(x+x1*sx,y+y1*sy,x+x2*sx,y+y2*sy,outline=color,width=2)
            self.canvas.create_text(x+x1*sx,y+max(0,y1*sy-16),text=f"{i+1} {CLASSES.get(b['class_id'], b.get('label','?'))}",anchor='nw',fill=color)

    def select_box(self, event=None):
        selection = self.boxes.curselection()
        if not selection or not self.active(): return
        self.selected = selection[0]
        b = self.active()['boxes'][self.selected]
        self.kind.current(list(CLASSES).index(b['class_id']))
        for v, number in zip(self.coords,b['box']): v.set(str(number))
        self.render()

    def changed(self):
        self.active()['reviewed'] = True
        self.active()['annotation_origin'] = 'user_edited'
        self.active()['inclusion_explicit'] = True
        self.dirty = True
        self.refresh()
        self.autosave()

    def apply_box(self):
        if self.selected is None or not self.active(): return
        try:
            box = [float(v.get()) for v in self.coords]
            a = copy.deepcopy(self.active()); a['reviewed'] = True
            a['boxes'][self.selected] = {'class_id':list(CLASSES)[self.kind.current()], 'box':box}
            validate_annotations({'schema':'sidevision-annotations-v1','frames':[a]})
            self.active()['boxes'] = a['boxes']; self.changed()
        except (ValueError, IndexError) as e: self.message.set(str(e))

    def delete_box(self):
        if self.selected is None or not self.active(): return
        self.active()['boxes'].pop(self.selected); self.selected = None; self.changed()

    def point(self,event):
        x,y,sx,sy = self.transform; f = self.frame()
        return max(0,min(f['width'],(event.x-x)/sx)),max(0,min(f['height'],(event.y-y)/sy))

    def press(self,event):
        if not self.active():
            self.message.set('먼저 이 장면 편집을 누르세요.'); return
        self.playing = False; self.drag = self.point(event)

    def motion(self,event):
        if self.drag is None: return
        self.canvas.delete('drag'); x,y,sx,sy = self.transform; px,py = self.point(event)
        self.canvas.create_rectangle(x+self.drag[0]*sx,y+self.drag[1]*sy,x+px*sx,y+py*sy,outline='white',tags='drag')

    def release(self,event):
        if self.drag is None: return
        start,self.drag = self.drag,None; end = self.point(event)
        box = [min(start[0],end[0]),min(start[1],end[1]),max(start[0],end[0]),max(start[1],end[1])]
        self.canvas.delete('drag')
        if min(box[2]-box[0],box[3]-box[1]) < 2: return
        b = {'class_id':list(CLASSES)[self.kind.current()], 'box':box}
        if self.mode.current()==1:
            if self.selected is None: self.message.set('목록에서 수정할 상자를 먼저 선택하세요.'); return
            self.active()['boxes'][self.selected] = b
        else:
            self.active()['boxes'].append(b); self.selected = len(self.active()['boxes'])-1
        self.changed()

    def review(self):
        include = self.reviewed.get()
        if not self.active():
            self.annotations[self.frame()['index']] = model_annotation(self.frame())
        self.playing = False
        self.active()['reviewed'] = include; self.dirty = True
        self.active()['inclusion_explicit'] = True
        self.refresh()
        self.autosave()

    def policy_changed(self):
        self.dirty = True
        self.refresh()
        self.autosave()

    def note_changed(self,*args):
        a = self.active()
        if a and a.get('note','') != self.note.get():
            a['note'] = self.note.get(); self.dirty = True
            if self.autosave_job: self.after_cancel(self.autosave_job)
            self.save_status.set('자동 저장 대기…')
            self.autosave_job = self.after(350, self.autosave)

    def jump_saved(self,event=None):
        chosen = self.saved.current()
        if chosen >= 0:
            frame_index = self.saved_indices[chosen]
            self.show(next(i for i,f in enumerate(self.frames) if f['index']==frame_index))

    def remove_frame(self):
        self.reviewed.set(False)
        self.review()
        self.message.set('현재 장면을 학습에서 제외했습니다. 수정한 상자는 보존됩니다.')

    def pending_candidates(self):
        if self.candidates is None:
            self.candidates = suggest_candidates(self.frames)
        pending = []
        for candidate in self.candidates:
            if not self.include_low_candidates.get() and candidate['reasons'] == ['낮은 신뢰도']:
                continue
            if candidate['key'] in self.dismissed_candidates:
                continue
            annotation = self.annotations.get(candidate['frame_index'])
            if annotation is not None:
                if annotation.get('inclusion_explicit') and not annotation['reviewed']:
                    continue
                # A deleted/reclassified/redrawn box no longer needs the original suggestion.
                if not any(b['class_id']==candidate['class_id'] and b['box']==candidate['box'] for b in annotation['boxes']):
                    continue
            pending.append(candidate)
        return pending

    def goto_candidate(self, candidate, edit=False):
        self.show(candidate['position'])
        self.candidate_focus = candidate
        if edit:
            self.edit()
            matches = [(iou(b['box'],candidate['box']),i) for i,b in enumerate(self.active()['boxes'])
                       if b['class_id']==candidate['class_id']]
            if matches:
                self.selected = max(matches)[1]
                self.refresh()
        self.render()
        self.message.set(f"수정 후보 · 원본 {candidate['source_time_s']:.3f}초 · {' / '.join(candidate['reasons'])} · 오탐 확정이 아닙니다. 앞뒤 장면도 확인하세요.")

    def next_candidate(self):
        candidates = self.pending_candidates()
        if not candidates:
            self.message.set('남은 수정 후보가 없습니다. 후보가 없어도 인식이 정확하다는 뜻은 아닙니다.')
            return
        previous = self.candidate_focus['key'] if self.candidate_focus else None
        index = next((i+1 for i,c in enumerate(candidates) if c['key']==previous),0) % len(candidates)
        self.goto_candidate(candidates[index], edit=True)

    def open_candidates(self):
        if self.candidate_window is not None and self.candidate_window.winfo_exists():
            self.candidate_window.destroy()
        window = tk.Toplevel(self); self.candidate_window = window
        window.title('Sidevision · 수정 후보 추천'); window.geometry('1000x440')
        ttk.Label(window,text='잠깐 나타남: 최대 3개 연속 분석 프레임·주변 시간 0.35초 이하 / 낮은 신뢰도: 0.40 미만\n겹친 위치의 종류 변경도 표시합니다. 추천은 오탐 판정이 아니며 추적 끊김·가림·실제 출현일 수 있습니다.').pack(anchor='w',padx=10,pady=8)
        frame = ttk.Frame(window); frame.pack(fill='both',expand=True,padx=10)
        tree = ttk.Treeview(frame,columns=('time','index','class','confidence','reason'),show='headings',selectmode='browse')
        for key,title,width in [('time','영상 시간',90),('index','프레임',70),('class','종류',100),('confidence','신뢰도',80),('reason','추천 이유',540)]:
            tree.heading(key,text=title);tree.column(key,width=width,stretch=key=='reason')
        scrollbar = ttk.Scrollbar(frame,orient='vertical',command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set);scrollbar.pack(side='right',fill='y');tree.pack(fill='both',expand=True)
        rows = {}
        count = tk.StringVar();ttk.Label(window,textvariable=count).pack(anchor='w',padx=10)
        def refresh():
            for item in tree.get_children():tree.delete(item)
            rows.clear()
            for c in self.pending_candidates():
                rows[c['key']]=c
                tree.insert('', 'end', iid=c['key'], values=(f"{c['source_time_s']:.3f}초",c['frame_index'],CLASSES.get(c['class_id'],str(c['class_id'])),f"{c['confidence']:.3f}",' / '.join(c['reasons'])))
            count.set(f'남은 후보 {len(rows)}개 · 높은 우선순위부터 표시 · 선택하면 원본 장면으로 이동')
        def chosen():
            selected = tree.selection()
            return rows.get(selected[0]) if selected else None
        def select(event=None):
            c=chosen()
            if c:self.goto_candidate(c)
        def edit(event=None):
            c=chosen()
            if c:
                self.goto_candidate(c,edit=True);window.withdraw()
        def dismiss():
            c=chosen()
            if c:
                self.dismissed_candidates.add(c['key']);self.dirty=True;self.autosave();refresh()
        ttk.Checkbutton(window, text='낮은 신뢰도만 있는 후보도 표시', variable=self.include_low_candidates, command=refresh).pack(anchor='w',padx=10)
        tree.bind('<<TreeviewSelect>>',select);tree.bind('<Double-1>',edit)
        buttons=ttk.Frame(window);buttons.pack(fill='x',padx=10,pady=8)
        for title,command in [('선택 후보 편집',edit),('정상 확인 · 후보에서 제외',dismiss),('목록 새로고침',refresh)]:
            ttk.Button(buttons,text=title,command=command).pack(side='left',padx=4)
        refresh()

    def document(self, reviewed=False):
        return {'schema':'sidevision-annotations-v1', **{k:self.meta[k] for k in ('source_identity','source_name','inputs','source_fps')},
                'inclusion_policy_version': 2, 'include_untouched': self.include_untouched.get(),
                'dismissed_candidates': sorted(self.dismissed_candidates),
                'frames':included_frames(self.frames, self.annotations, self.include_untouched.get()) if reviewed else
                         copy.deepcopy([self.annotations[i] for i in sorted(self.annotations)])}

    def save(self):
        target = self.directory / f'annotations-desktop-{time.time_ns()}.json'
        target.write_text(json.dumps(self.document(),ensure_ascii=False,indent=2),encoding='utf-8')
        self.autosave()
        self.dirty=False; self.message.set(f'편집 저장 완료: {target}'); return target

    def autosave(self):
        if self.autosave_job:
            self.after_cancel(self.autosave_job); self.autosave_job=None
        if not self.store:
            self.save_status.set('자동 저장 사용 불가 · 수동 저장 필요')
            return False
        try:
            if self.restore_backup is not None:
                backup=self.directory/f'annotations-autosave-backup-{time.time_ns()}.json'
                with backup.open('x',encoding='utf-8') as stream:
                    json.dump(self.restore_backup,stream,ensure_ascii=False,indent=2)
                self.restore_backup=None
            self.store.save(self.document())
            self.dirty=False
            self.save_status.set('자동 저장 완료 · '+time.strftime('%H:%M:%S'))
            return True
        except Exception as e:
            self.dirty=True
            self.save_status.set('자동 저장 실패 · 편집 저장 필요')
            self.message.set(str(e))
            return False

    def validate_document(self, doc):
        if type(doc.get('include_untouched', True)) is not bool or not isinstance(doc.get('dismissed_candidates', []), list) or any(not isinstance(k, str) for k in doc.get('dismissed_candidates', [])):
            raise ValueError('학습 포함 설정 또는 후보 확인 정보가 잘못되었습니다.')
        if doc.get('source_identity')!=self.meta['source_identity'] or doc.get('inputs')!=self.meta['inputs']:
            raise ValueError('다른 원본의 정답 자료입니다.')
        check=copy.deepcopy(doc)
        for f in check['frames']:
            if type(f.get('reviewed')) is not bool: raise ValueError('검토 상태가 잘못되었습니다.')
            f['reviewed']=True
        if check.get('schema')!='sidevision-annotations-v1': raise ValueError('지원하지 않는 정답 파일입니다.')
        if check['frames']: validate_annotations(check)
        known={f['index']:(f['width'],f['height']) for f in self.frames}
        if any(known.get(f['index'])!=(f['width'],f['height']) for f in doc['frames']):
            raise ValueError('보고서에 없는 프레임입니다.')

    def load(self):
        path = filedialog.askopenfilename(parent=self, initialdir=self.directory, filetypes=[('정답 JSON','*.json')])
        if not path: return
        try:
            doc = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            self.validate_document(doc)
            if self.dirty and not messagebox.askyesno('불러오기','저장하지 않은 편집을 교체할까요?',parent=self): return
            self.annotations, include = restore_policy(doc, self.frames)
            self.include_untouched.set(include)
            self.dismissed_candidates = set(doc.get('dismissed_candidates', []))
            self.dirty=True; self.selected=None
            self.refresh(); self.message.set(f'불러옴: {path}')
            self.autosave()
        except Exception as e: messagebox.showerror('불러오기 실패',str(e),parent=self)

    def export(self):
        if self.busy: return
        doc=self.document(reviewed=True)
        try: validate_annotations(doc)
        except ValueError as e: self.message.set(str(e)); return
        if not Path(self.source.get()).exists(): self.message.set('분석에 사용한 원본 파일/폴더를 선택하세요.'); return
        parent=filedialog.askdirectory(parent=self,title='학습 자료를 저장할 상위 폴더 (안에 새 폴더 생성)')
        if not parent: return
        self.save()
        stamp=time.time_ns()
        annotation=self.directory/f'annotations-reviewed-{stamp}.json'
        annotation.write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
        target=Path(parent)/f'sidevision-dataset-{stamp}'
        source,split=self.source.get(),self.split.get()
        self.busy=True; self.message.set('원본 확인 및 학습 자료 생성 중… 편집은 계속할 수 있습니다.')
        def work():
            try:
                export_dataset(annotation,source,target,split)
                self.events.put(f'학습 자료 완료: {target}')
            except Exception as e: self.events.put(f'학습 자료 생성 실패: {e}')
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        try:
            self.message.set(self.events.get_nowait()); self.busy=False
        except queue.Empty: pass
        self.poll_job=self.after(100,self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo('저장 중','학습 자료 생성 완료 후 닫아 주세요.',parent=self); return False
        if self.dirty:
            self.autosave()
        if self.dirty:
            answer=messagebox.askyesnocancel('편집 저장','수정한 정답을 저장하고 닫을까요?',parent=self)
            if answer is None: return False
            if answer: self.save()
        self.playing=False
        if self.autosave_job: self.after_cancel(self.autosave_job)
        if self.store: self.store.close()
        if self.play_job is not None: self.after_cancel(self.play_job)
        self.after_cancel(self.poll_job)
        self.cap.release(); self.destroy(); return True
