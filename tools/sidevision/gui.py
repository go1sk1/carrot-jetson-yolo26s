"""Small local launcher. Inference runs in a child process, never in the UI thread."""
import queue
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


def launch():
    from PIL import Image, ImageTk
    from .preview import PREFIX
    # The desktop runtime's MSIX Tcl resources need a local copy (prepared once).
    local_tcl = Path(sys.prefix) / 'tcl'
    if (local_tcl / 'tcl8.6' / 'init.tcl').is_file():
        os.environ.setdefault('TCL_LIBRARY', str(local_tcl / 'tcl8.6'))
        os.environ.setdefault('TK_LIBRARY', str(local_tcl / 'tk8.6'))
    root = tk.Tk()
    root.title('Sidevision — 녹화 영상 시험도구')
    root.geometry('1080x900')
    repo = Path(__file__).resolve().parents[2]
    source, model, device = tk.StringVar(), tk.StringVar(value='yolo26s.pt'), tk.StringVar(value='cpu')
    stride, limit = tk.StringVar(value='1'), tk.StringVar(value='0')
    output = tk.StringVar(value=str(repo / 'sidevision-data' / 'runs'))
    proc, last_result = None, None
    closing = False
    cancel_pending = False
    messages = queue.Queue()
    previews = queue.Queue(maxsize=1)
    preview_photo = None
    ttk.Label(root, text='Sidevision · 영상 분석', font=('', 19)).pack(pady=12)
    ttk.Label(root, text='기본 모델: YOLO26s 640 · 실제 Jetson은 FP16 엔진 사용 · 차량 제어 없음').pack()
    form = ttk.Frame(root, padding=12); form.pack(fill='x')
    def field(row, label, var):
        ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=5, pady=6)
        ttk.Entry(form, textvariable=var, width=70).grid(row=row, column=1, sticky='ew')
    field(0, '입력 파일 / 이미지 폴더', source)
    ttk.Button(form, text='영상 선택', command=lambda: source.set(filedialog.askopenfilename() or source.get())).grid(row=0,column=2)
    ttk.Button(form, text='이미지 폴더', command=lambda: source.set(filedialog.askdirectory() or source.get())).grid(row=1,column=2)
    field(1, '모델 (.pt / .engine)', model)
    field(2, '실행 장치 (cpu / 0)', device)
    field(3, '프레임 간격 (1=전체)', stride)
    field(4, '분석 프레임 제한 (0=전체)', limit)
    field(5, '결과 보관 폴더', output)
    preview_label = ttk.Label(root, text='분석을 시작하면 현재 분석 중인 영상과 검출 상자가 표시됩니다.', anchor='center')
    preview_label.pack(fill='both', expand=True, padx=12, pady=4)
    preview_status = tk.StringVar(value='분석 속도에 맞춰 표시 · 원본 재생속도와 다를 수 있습니다')
    ttk.Label(root, textvariable=preview_status).pack()
    log = tk.Text(root, height=5, wrap='word'); log.pack(fill='x', padx=12)
    buttons=ttk.Frame(root,padding=12);buttons.pack(fill='x')
    def start():
        nonlocal proc, last_result, cancel_pending, preview_photo
        if proc and proc.poll() is None:
            return
        try:
            if not Path(source.get()).exists(): raise ValueError('입력 파일을 선택하세요.')
            s, n = int(stride.get()), int(limit.get())
            if s < 1 or n < 0: raise ValueError('간격은 1 이상, 제한은 0 이상이어야 합니다.')
            last_result = Path(output.get()).resolve() / (time.strftime('%Y%m%d-%H%M%S') + '-' + str(time.time_ns()%1000000))
            cancel_pending = False
            while not previews.empty(): previews.get_nowait()
            preview_photo = None
            preview_label.configure(image='', text='모델을 불러오고 첫 프레임을 분석하는 중입니다…')
            preview_status.set('분석 준비 중')
            cmd=[sys.executable,'-m','tools.sidevision','analyze',source.get(),'--output',str(last_result),
                 '--model',model.get(),'--device',device.get(),'--stride',str(s),'--max-frames',str(n),'--live-preview']
            proc=subprocess.Popen(cmd,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
                                  env={**__import__('os').environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'})
            current_proc=proc
            def read():
                for line in current_proc.stdout:
                    if line.startswith(PREFIX):
                        try:
                            item = json.loads(line[len(PREFIX):])
                            try: previews.get_nowait()
                            except queue.Empty: pass
                            previews.put_nowait(item)
                        except (ValueError, queue.Full): pass
                    else: messages.put(line)
                messages.put(f'\n종료 코드: {current_proc.wait()}\n')
            threading.Thread(target=read,daemon=True).start()
        except Exception as e: messagebox.showerror('시작 실패',str(e))
    def stop():
        nonlocal cancel_pending
        if proc and proc.poll() is None:
            cancel_pending = True
            messages.put('현재 프레임 처리 후 중단합니다. 부분 결과는 완료 결과로 사용하지 마세요.\n')
    def view():
        if last_result and (last_result/'report.html').is_file(): webbrowser.open((last_result/'report.html').as_uri())
        else: messagebox.showinfo('결과', '분석 완료 후 결과를 열 수 있습니다.')
    ttk.Button(buttons,text='분석 시작',command=start).pack(side='left',padx=5)
    ttk.Button(buttons,text='중단',command=stop).pack(side='left',padx=5)
    ttk.Button(buttons,text='결과 열기',command=view).pack(side='left',padx=5)
    def poll():
        nonlocal preview_photo
        while not messages.empty(): log.insert('end',messages.get());log.see('end')
        try:
            item = previews.get_nowait()
            with Image.open(io.BytesIO(base64.b64decode(item['jpeg']))) as picture:
                picture.thumbnail((max(100, preview_label.winfo_width()), max(100, preview_label.winfo_height())))
                preview_photo = ImageTk.PhotoImage(picture)
            preview_label.configure(image=preview_photo, text='')
            preview_status.set(f"원본 {item['source_time_s']:.2f}초 · 프레임 {item['index']} · "
                               f"검출 {item['objects']}개 · 추론·추적 {item['processing_ms']:.1f} ms")
        except queue.Empty:
            pass
        if cancel_pending and last_result and last_result.is_dir() and proc and proc.poll() is None:
            (last_result/'cancel.request').touch(exist_ok=True)
        if closing and (proc is None or proc.poll() is not None):
            root.destroy()
            return
        root.after(100,poll)
    def close():
        nonlocal closing
        if proc and proc.poll() is None:
            if not messagebox.askyesno('분석 중', '분석을 중단하고 닫을까요?'): return
            closing = True
            stop()
            return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    poll();root.mainloop()
