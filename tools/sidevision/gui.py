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
    root.geometry(f'1080x{min(800, root.winfo_screenheight()-100)}+20+20')
    repo = Path(__file__).resolve().parents[2]
    source, model, device = tk.StringVar(), tk.StringVar(value='auto'), tk.StringVar(value='cpu')
    stride, limit = tk.StringVar(value='1'), tk.StringVar(value='0')
    output = tk.StringVar(value=str(repo / 'sidevision-data' / 'runs'))
    proc, last_result = None, None
    closing = False
    cancel_pending = False
    messages = queue.Queue()
    previews = queue.Queue(maxsize=1)
    preview_photo = None
    export_busy = False
    editors = []
    selected_result = None
    folder_queue = []
    folder_mode = False
    completed_results = []
    handled_proc = None
    result_text = tk.StringVar(value='이번 실행 결과: 아직 없음')
    ttk.Label(root, text='Sidevision · 영상 분석', font=('', 19)).pack(pady=12)
    ttk.Label(root, text='영상 분석 → 정답 수정 → 수정 완료 · 다음 분석은 검증된 누적 모델 + 공통 규칙 사용').pack()
    form = ttk.Frame(root, padding=12); form.pack(fill='x')
    def field(row, label, var):
        ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=5, pady=6)
        ttk.Entry(form, textvariable=var, width=70).grid(row=row, column=1, sticky='ew')
    field(0, '입력 파일 / 이미지 폴더', source)
    ttk.Button(form, text='영상 폴더 선택 · 자동 분석', command=lambda: choose_folder()).grid(row=0,column=2)
    ttk.Button(form, text='이미지 폴더', command=lambda: source.set(filedialog.askdirectory() or source.get())).grid(row=1,column=2)
    field(1, '모델 (auto=누적 모델 자동)', model)
    ttk.Button(form,text='모델 선택',command=lambda:model.set(filedialog.askopenfilename(filetypes=[('모델','*.pt *.engine')]) or model.get())).grid(row=2,column=2)
    field(2, '실행 장치 (cpu / 0)', device)
    field(3, '프레임 간격 (1=전체)', stride)
    field(4, '분석 프레임 제한 (0=전체)', limit)
    field(5, '결과 보관 폴더', output)
    ttk.Button(form, text='단일 영상 선택', command=lambda: source.set(filedialog.askopenfilename() or source.get())).grid(row=3,column=2)
    advanced_widgets = [widget for widget in form.winfo_children() if int(widget.grid_info().get('row', 0)) > 0]
    for widget in advanced_widgets: widget.grid_remove()
    settings_bar = ttk.Frame(root); settings_bar.pack(fill='x', padx=12)
    advanced_visible = False
    def toggle_settings():
        nonlocal advanced_visible
        advanced_visible = not advanced_visible
        for widget in advanced_widgets:
            if advanced_visible: widget.grid()
            else: widget.grid_remove()
        if advanced_visible: advanced_actions.pack(fill='x', before=buttons, padx=12)
        else: advanced_actions.pack_forget()
    ttk.Button(settings_bar, text='고급 분석 설정', command=toggle_settings).pack(side='left')
    analyze_road=tk.BooleanVar(value=True)
    ttk.Checkbutton(settings_bar,text='도로·차선도 분석',variable=analyze_road).pack(side='left')
    policy_status = tk.StringVar()
    ttk.Label(settings_bar, textvariable=policy_status).pack(side='left', padx=8)
    def update_policy_status():
        from .profile import load_profile
        try:
            profile = load_profile()
            active = profile['active_model']
            selected = ('누적 모델' if active else '기본 YOLO26s') + ' 자동 선택' if model.get() == 'auto' else '수동 모델 선택'
            policy_status.set(f"{selected} · 차량 중복 정리 {'켜짐' if profile['rules']['vehicle_duplicate_filter'] else '꺼짐'} · 규칙 v{profile['revision']}")
        except Exception as e:
            policy_status.set(f'인식 설정 확인 필요: {e}')
    update_policy_status()
    root.bind('<FocusIn>', lambda _: update_policy_status())
    def policy_dialog():
        from .profile import load_profile, set_duplicate_filter
        dialog = tk.Toplevel(root); dialog.title('공통 인식 규칙'); dialog.geometry('620x200')
        enabled = tk.BooleanVar(value=load_profile()['rules']['vehicle_duplicate_filter'])
        ttk.Checkbutton(dialog, text='car / truck / bus 박스가 80% 이상 겹치면 신뢰도가 높은 하나만 유지', variable=enabled).pack(padx=12,pady=12)
        ttk.Label(dialog,text='실제 트럭을 car로 강제 변경하지 않습니다.\n개별 상자 수정·삭제는 수정 완료 후 누적 학습에 반영합니다.\n겹친 서로 다른 차량이 합쳐질 수 있으므로 필요하면 이 규칙을 끄세요.').pack(pady=8)
        def save_policy():
            try:
                set_duplicate_filter(enabled.get()); update_policy_status(); dialog.destroy()
            except Exception as e: messagebox.showerror('규칙 저장 실패',str(e),parent=dialog)
        ttk.Button(dialog,text='다음 분석에 적용',command=save_policy).pack()
    ttk.Button(settings_bar,text='공통 규칙',command=policy_dialog).pack(side='right')
    preview_label = ttk.Label(root, text='분석을 시작하면 현재 분석 중인 영상과 검출 상자가 표시됩니다.', anchor='center')
    preview_label.pack(fill='both', expand=True, padx=12, pady=4)
    preview_status = tk.StringVar(value='분석 속도에 맞춰 표시 · 원본 재생속도와 다를 수 있습니다')
    ttk.Label(root, textvariable=preview_status).pack()
    ttk.Label(root, textvariable=result_text, wraplength=1000).pack(fill='x', padx=12)
    completed_box = ttk.Combobox(root, state='readonly')
    completed_box.pack(fill='x', padx=12)
    def select_completed(_=None):
        nonlocal selected_result
        index = completed_box.current()
        if 0 <= index < len(completed_results):
            selected_result = completed_results[index][1]
            edit_result()
    completed_box.bind('<<ComboboxSelected>>', select_completed)
    log = tk.Text(root, height=5, wrap='word'); log.pack(fill='x', padx=12)
    buttons=ttk.Frame(root,padding=12);buttons.pack(fill='x')
    advanced_actions = ttk.Frame(root)
    def choose_folder():
        nonlocal folder_mode, selected_result
        if proc and proc.poll() is None:
            messagebox.showinfo('분석 중', '현재 폴더 분석을 마치거나 중단한 후 선택하세요.')
            return
        directory = filedialog.askdirectory(title='영상과 rlog가 함께 들어 있는 폴더 선택 (하위 폴더 포함)')
        if not directory: return
        try:
            from .folders import scan_folder
            pairs = scan_folder(directory)
            if not pairs: raise ValueError('분석 가능한 영상이 없습니다.')
            folder_queue[:] = pairs
            completed_results.clear()
            selected_result = None
            completed_box['values'] = []
            completed_box.set('완료된 구간이 여기에 표시됩니다.')
            folder_mode = True
            messages.put(f"폴더 자동 분석: 영상 {len(pairs)}개 · rlog 연결 {sum(p['rlog'] is not None for p in pairs)}개\n")
            next_segment()
        except Exception as e: messagebox.showerror('폴더 선택 실패',str(e))
    def next_segment():
        if folder_queue:
            pair = folder_queue.pop(0)
            source.set(str(pair['video']))
            start(from_folder=True)
    def start(from_folder=False):
        nonlocal proc, last_result, cancel_pending, preview_photo, selected_result
        nonlocal folder_mode
        if proc and proc.poll() is None:
            return
        try:
            if not from_folder:
                folder_mode = False
                folder_queue.clear()
            last_result = None
            if not from_folder: selected_result = None
            result_text.set('이번 실행 결과: 입력 확인 중')
            update_policy_status()
            if not Path(source.get()).exists(): raise ValueError('입력 파일을 선택하세요.')
            s, n = int(stride.get()), int(limit.get())
            if s < 1 or n < 0: raise ValueError('간격은 1 이상, 제한은 0 이상이어야 합니다.')
            last_result = Path(output.get()).resolve() / (time.strftime('%Y%m%d-%H%M%S') + '-' + str(time.time_ns()%1000000))
            result_text.set(f'이번 실행 결과: {last_result} (분석 중)')
            cancel_pending = False
            while not previews.empty(): previews.get_nowait()
            preview_photo = None
            preview_label.configure(image='', text='모델을 불러오고 첫 프레임을 분석하는 중입니다…')
            preview_status.set('분석 준비 중')
            cmd=[sys.executable,'-B','-m','tools.sidevision','analyze',source.get(),'--output',str(last_result),
                 '--model',model.get(),'--device',device.get(),'--stride',str(s),'--max-frames',str(n),'--live-preview']
            if analyze_road.get():cmd.append('--road')
            proc=subprocess.Popen(cmd,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
                                  env={**__import__('os').environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'})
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
        except Exception as e:
            folder_queue.clear()
            folder_mode = False
            result_text.set(f'이번 실행 시작 실패: {e}')
            messagebox.showerror('시작 실패',str(e))
    def stop():
        nonlocal cancel_pending, folder_mode
        folder_queue.clear()
        folder_mode = False
        if proc and proc.poll() is None:
            cancel_pending = True
            messages.put('현재 프레임 처리 후 중단합니다. 부분 결과는 완료 결과로 사용하지 마세요.\n')
    def view():
        candidate = selected_result or last_result
        if candidate and (candidate/'report.html').exists():
            open_result(candidate)
            return
        if proc and proc.poll() is None:
            messagebox.showinfo('분석 중', '현재 분석이 끝난 뒤 결과를 열 수 있습니다.')
            return
        if last_result:
            open_result(last_result)
        else:
            messagebox.showinfo('결과', '이번 분석 결과가 없습니다. 저장 결과 선택으로 기존 보고서를 열 수 있습니다.')
    def open_result(directory):
        nonlocal selected_result
        try:
            from .reports import refresh_report
            report = refresh_report(directory)
            selected_result = Path(directory)
            messages.put(f'보고서 열기: {report}\n')
            webbrowser.open(report.as_uri() + '?view=' + str(time.time_ns()))
        except Exception as e:
            messagebox.showerror('결과 열기 실패', str(e))
    def choose_result():
        path = filedialog.askopenfilename(title='열 보고서 선택', initialdir=output.get(), filetypes=[('분석 보고서', 'report.html')])
        if path:
            open_result(Path(path).parent)
    def edit_result():
        nonlocal selected_result
        candidate = selected_result or last_result
        if candidate is None or not (candidate/'report.html').exists():
            path = filedialog.askopenfilename(title='정답을 편집할 분석 보고서 선택', initialdir=output.get(), filetypes=[('분석 보고서','report.html')])
            if not path: return
            candidate = Path(path).parent
        try:
            from .editor import Editor
            for editor in editors:
                if editor.winfo_exists() and editor.directory.resolve() == candidate.resolve():
                    editor.deiconify(); editor.lift(); editor.focus_force()
                    return
            editor = Editor(root, candidate, source.get())
            editors.append(editor)
            selected_result = candidate
        except Exception as e:
            messagebox.showerror('정답 편집 열기 실패',str(e))
    def dataset_dialog():
        if export_busy:
            messagebox.showinfo('내보내기 중', '현재 학습 자료 생성이 끝날 때까지 기다려 주세요.')
            return
        dialog = tk.Toplevel(root); dialog.title('학습 자료 만들기'); dialog.geometry('850x300')
        annotation = tk.StringVar()
        original = tk.StringVar(value=source.get())
        destination = tk.StringVar(value=str(repo/'sidevision-data'/'datasets'/time.strftime('%Y%m%d-%H%M%S')))
        split = tk.StringVar(value='train')
        for row, (label, var) in enumerate([('검토 완료 JSON', annotation), ('분석한 원본 파일 / 이미지 폴더', original), ('새 출력 폴더', destination)]):
            ttk.Label(dialog, text=label).grid(row=row, column=0, padx=6, pady=8)
            ttk.Entry(dialog, textvariable=var, width=70).grid(row=row, column=1)
        ttk.Button(dialog, text='JSON 선택', command=lambda: annotation.set(filedialog.askopenfilename(parent=dialog, filetypes=[('정답 JSON','*.json')]) or annotation.get())).grid(row=0,column=2)
        ttk.Button(dialog, text='원본 파일', command=lambda: original.set(filedialog.askopenfilename(parent=dialog) or original.get())).grid(row=1,column=2)
        ttk.Button(dialog, text='이미지 폴더', command=lambda: original.set(filedialog.askdirectory(parent=dialog) or original.get())).grid(row=2,column=2)
        ttk.Label(dialog,text='이 주행 자료의 용도').grid(row=3,column=0)
        ttk.Combobox(dialog,textvariable=split,values=['train','val','test'],state='readonly').grid(row=3,column=1,sticky='w')
        ttk.Label(dialog,text='train=학습 / val=검증 / test=최종 시험. 같은 주행은 한 용도로 묶으세요.\n원본의 SHA256을 확인하며, 기존 출력 폴더는 덮어쓰지 않습니다.').grid(row=4,column=0,columnspan=3,pady=12)
        def export():
            nonlocal export_busy
            if export_busy: return
            values = (annotation.get(), original.get(), destination.get(), split.get())
            if not all(values):
                messagebox.showerror('입력 필요','JSON·원본·새 출력 폴더를 지정하세요.',parent=dialog)
                return
            export_busy = True
            dialog.destroy()
            messages.put('학습 자료 생성 중…\n')
            def work():
                nonlocal export_busy
                try:
                    from .dataset import export_dataset
                    target = export_dataset(*values)
                    messages.put(f'학습 자료 완료: {target}\n')
                except Exception as e:
                    messages.put(f'학습 자료 생성 실패: {e}\n')
                finally:
                    export_busy = False
            threading.Thread(target=work,daemon=True).start()
        ttk.Button(dialog,text='검토 완료 장면을 이미지 + YOLO 정답으로 저장',command=export).grid(row=5,column=0,columnspan=3)
    ttk.Button(advanced_actions,text='수동 분석 시작',command=start).pack(side='left',padx=5)
    ttk.Button(buttons,text='중단',command=stop).pack(side='left',padx=5)
    ttk.Button(buttons,text='분석 보고서',command=view).pack(side='left',padx=5)
    def road_result():
        try:
            pointer = repo/'sidevision-data'/'config'/'road-comparison.json'
            if not pointer.is_file():
                messagebox.showinfo('도로·차선 비교', '아직 완료된 젯슨 비교 결과가 없습니다.')
                return
            report = Path(json.loads(pointer.read_text(encoding='utf-8'))['report'])
            if not report.is_file():
                raise FileNotFoundError('비교 보고서가 이동되거나 삭제되었습니다.')
            webbrowser.open(report.resolve().as_uri() + '?view=' + str(time.time_ns()))
        except Exception as exc:
            messagebox.showerror('도로·차선 비교 열기 실패', str(exc))
    ttk.Button(buttons,text='도로·차선 비교',command=road_result).pack(side='left',padx=5)
    def neural_panel():
        from .neural_ui import launch as launch_neural
        panel=launch_neural(root)
        if panel is not None:editors.append(panel)
    ttk.Button(buttons,text='통합신경망',command=neural_panel).pack(side='left',padx=5)
    def learning_panel():
        from .learning_ui import launch as launch_learning
        editors.append(launch_learning(root))
    ttk.Button(buttons,text='주행 수정 후보 · Drive / USB',command=learning_panel).pack(side='left',padx=5)
    ttk.Button(advanced_actions,text='저장 결과 선택',command=choose_result).pack(side='left',padx=5)
    ttk.Button(buttons,text='정답 수정',command=edit_result).pack(side='left',padx=5)
    ttk.Button(advanced_actions,text='기존 JSON 변환',command=dataset_dialog).pack(side='left',padx=5)
    def bundle_export():
        nonlocal export_busy
        if export_busy: return
        path = filedialog.asksaveasfilename(title='젯슨 이전 묶음 저장', defaultextension='.zip',
            initialfile='sidevision-jetson-'+time.strftime('%Y%m%d-%H%M%S')+'.zip', filetypes=[('이전 묶음','*.zip')])
        if not path: return
        export_busy = True
        def work():
            nonlocal export_busy
            try:
                from .profile import export_bundle
                export_bundle(path)
                messages.put(f'젯슨 이전 묶음 저장 완료 (모델 + 규칙 + 적용 코드): {path}\n')
            except Exception as e: messages.put(f'젯슨 이전 묶음 저장 실패: {e}\n')
            finally: export_busy = False
        threading.Thread(target=work,daemon=True).start()
    ttk.Button(buttons,text='젯슨 이전 묶음 저장',command=bundle_export).pack(side='left',padx=5)
    def poll():
        nonlocal preview_photo, handled_proc, selected_result, folder_mode
        if proc and proc.poll() is not None and handled_proc is not proc:
            handled_proc = proc
            result_text.set(f'이번 실행 결과: {last_result} (종료 코드 {proc.returncode})')
            if proc.returncode == 0 and last_result:
                completed_results.append((source.get(), last_result))
                completed_box['values'] = [f'{i+1}. {Path(s).name}' for i,(s,_) in enumerate(completed_results)]
                completed_box.current(len(completed_results)-1)
                selected_result = last_result
                if not folder_queue and not closing and not cancel_pending:
                    edit_result()
            elif folder_mode:
                folder_queue.clear()
                folder_mode = False
                messages.put('분석 실패로 나머지 구간의 자동 실행을 중단했습니다.\n')
            if folder_mode and folder_queue and not closing:
                root.after(0, next_segment)
            else:
                folder_mode = False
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
        if closing and not export_busy and (proc is None or proc.poll() is not None):
            root.destroy()
            return
        root.after(100,poll)
    def close():
        nonlocal closing
        for editor in editors:
            if editor.winfo_exists() and not editor.close(): return
        if export_busy:
            messagebox.showinfo('내보내기 중', '학습 자료 저장이 끝난 뒤 창을 닫아 주세요.')
            return
        if proc and proc.poll() is None:
            if not messagebox.askyesno('분석 중', '분석을 중단하고 닫을까요?'): return
            closing = True
            stop()
            return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    poll();root.mainloop()
