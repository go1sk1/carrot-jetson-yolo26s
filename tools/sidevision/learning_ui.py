"""Drive/USB candidate inbox inside the existing desktop tool."""
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox


def launch(parent):
    repo=Path(__file__).resolve().parents[2];root=repo/'sidevision-data/review-inbox'
    window=tk.Toplevel(parent);window.title('주행 수정 후보 · Drive / USB');window.geometry('970x440')
    status=tk.StringVar(value='Drive에서 받기 또는 USB 선택 → 후보 열기 → 수정 완료')
    ttk.Label(window,textvariable=status,wraplength=920).pack(padx=12,pady=12)
    tree=ttk.Treeview(window,columns=('time','reasons','frames'),show='headings',height=10)
    for name,label in [('time','촬영 시각 (UTC)'),('reasons','추천 이유 · 오탐 확정 아님'),('frames','장면 수')]:tree.heading(name,text=label)
    tree.column('reasons',width=510);tree.column('frames',width=70);tree.pack(fill='both',expand=True,padx=12)
    labels={'vehicle_class_duplicate':'차량 종류 중복','repeated_class_flip':'종류 반복 변경',
            'brief_object_flash':'순간 객체 튐','road_or_lane_discontinuity':'도로·차선 급변'}
    events=queue.Queue();busy=False;editors=[]
    def refresh():
        tree.delete(*tree.get_children())
        for p in sorted(root.glob('*/event.json'),reverse=True):
            if not (p.parent/'status.json').is_file():continue
            if json.loads((p.parent/'status.json').read_text())['state']!='complete':continue
            meta=json.loads(p.read_text(encoding='utf-8'))
            reasons=' / '.join(sorted({labels.get(r['code'],r['code']) for r in meta['reasons']}))
            tree.insert('', 'end', iid=str(p.parent), values=(meta['created_utc'],reasons,meta['frames']))
    def start(fn):
        nonlocal busy
        if busy:return
        busy=True;status.set('후보 자료 확인·가져오기 중…')
        def worker():
            try:fn();events.put('가져오기 완료 · 후보를 두 번 클릭하면 바로 편집합니다.')
            except Exception as e:events.put(str(e))
        threading.Thread(target=worker,daemon=True).start()
    def usb():
        folder=filedialog.askdirectory(parent=window,title='USB 드라이브 또는 candidates 폴더 선택')
        if folder:
            from .event_inbox import import_folder
            start(lambda:import_folder(folder,root))
    def drive():
        def work():
            from .cloud_queue import DriveQueue
            from .event_inbox import import_folder
            config=repo/'sidevision-data/config/cloud-settings.json'
            if not config.is_file():raise ValueError('설치 도구의 Google Drive 연결을 먼저 한 번 실행하세요.')
            download=repo/'sidevision-data/cloud-downloads'
            DriveQueue(json.loads(config.read_text(encoding='utf-8'))).download(download)
            import_folder(download,root)
        start(work)
    def open_selected(_=None):
        if not tree.selection():return
        try:
            from .editor import Editor
            editors.append(Editor(window,Path(tree.selection()[0])))
        except Exception as e:messagebox.showerror('후보 열기 실패',str(e),parent=window)
    bar=ttk.Frame(window);bar.pack(pady=12)
    for label,fn in [('Drive에서 받기',drive),('USB / 폴더에서 받기',usb),('선택 후보 수정',open_selected),('목록 새로고침',refresh)]:ttk.Button(bar,text=label,command=fn).pack(side='left',padx=4)
    tree.bind('<Double-1>',open_selected)
    def poll():
        nonlocal busy
        try:status.set(events.get_nowait());busy=False;refresh()
        except queue.Empty:pass
        window._job=window.after(150,poll)
    def close():
        if busy:status.set('가져오기가 끝난 뒤 닫아 주세요.');return False
        for e in list(editors):
            if e.winfo_exists() and e.close() is False:return False
        window.after_cancel(window._job);window.destroy();return True
    window.close=close;window.protocol('WM_DELETE_WINDOW',close);refresh();poll();return window
