"""Small development panel: cached neural evaluation and portable YOLO feedback."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import webbrowser


def launch(parent):
    repo = Path(__file__).resolve().parents[2]
    pointer_path = repo/'sidevision-data/config/neural-workspace.json'
    if not pointer_path.is_file():
        messagebox.showinfo('통합신경망', '먼저 통합 녹화자료를 준비하세요.', parent=parent)
        return
    pointer = json.loads(pointer_path.read_text(encoding='utf-8'))
    window = tk.Toplevel(parent)
    window.title('Sidevision · 통합신경망 / 누적학습')
    window.geometry('850x410')
    ttk.Label(window, text='YOLO26s 객체 + YOLOP 도로·차선 + 콤마 예상 경로', font=('', 15)).pack(pady=12)
    ttk.Label(window, text='녹화자료 개발 단계 · 차량 제어 적용 없음').pack()
    status = tk.StringVar(value='준비됨')
    ttk.Label(window, textvariable=status, wraplength=800).pack(padx=15,pady=15)
    ttk.Label(window, text='내 영상 오탐: 정답 수정 → 상자 삭제·종류/크기 수정 → 수정 완료\n'
              '다른 사용자의 수정: 수정자료 묶음 저장 → ZIP 전달 → 아래에서 가져와 학습\n'
              '객체 모델이 바뀌면 새 인식 결과로 통합신경망 자료를 다시 만들고 검증해야 합니다.',
              wraplength=800).pack(padx=15,pady=10)
    process = None
    log_handle = None
    job_output = None
    job_kind = None
    poll_job = None
    def open_report():
        report = Path(pointer['latest_result'])/'report.html'
        if report.is_file():
            webbrowser.open(report.resolve().as_uri()+'?view='+str(time.time_ns()))
    def start(module, args, output, kind):
        nonlocal process, log_handle, job_output, job_kind
        if process is not None and process.poll() is None:
            return
        output.parent.mkdir(parents=True,exist_ok=True)
        log_handle = output.with_suffix('.log').open('w',encoding='utf-8')
        process = subprocess.Popen([sys.executable,'-B','-m',module,*args],cwd=repo,stdout=log_handle,stderr=subprocess.STDOUT,
            env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'})
        job_output,job_kind=output,kind
        status.set('학습·검증 실행 중… 완료 전까지 창을 유지하세요.')
    def retrain():
        if process is not None and process.poll() is None:return
        from .profile import load_profile
        profile=load_profile()
        identity={'active_model':profile['active_model'],'rules':profile['rules']}
        if identity!=pointer['pc_perception_at_build']:
            messagebox.showinfo('새 인식자료 필요','YOLO 모델 또는 규칙이 바뀌었습니다. 최신 인식 결과로 통합자료를 재생성한 뒤 학습하세요.',parent=window)
            return
        output=Path(pointer['dataset']).parent/('training-'+str(time.time_ns()))
        job=output.with_suffix('.json')
        job.write_text(json.dumps({'dataset':pointer['dataset'],'output':str(output),'epochs':8},ensure_ascii=False),encoding='utf-8')
        start('tools.sidevision.neural',['train',str(job)],output,'neural')
    def feedback():
        if process is not None and process.poll() is None:return
        from .training import validate_settings,inspect_dataset
        settings_path=repo/'sidevision-data/config/training-settings.json'
        try:
            settings=json.loads(settings_path.read_text(encoding='utf-8'))
            validate_settings(settings)
            inspect_dataset(settings['validation_dataset'],'val')
        except Exception:
            messagebox.showinfo('검증자료 설정','정답 수정 화면의 자동 학습 설정에서 별도 주행 val 자료를 먼저 설정하세요.',parent=window)
            return
        archive=filedialog.askopenfilename(parent=window,title='다른 사용자의 수정자료 묶음',filetypes=[('수정자료 ZIP','*.zip')])
        if not archive:return
        output=repo/'sidevision-data/feedback-inbox'/('feedback-'+str(time.time_ns()))
        start('tools.sidevision.feedback',['import-train',archive,'--output',str(output),'--settings',str(settings_path)],output,'feedback')
    def cancel():
        if process is not None and process.poll() is None and job_output is not None:
            target=job_output if job_kind=='neural' else job_output/'training'
            if target.is_dir():
                (target/'cancel.request').touch(exist_ok=True)
                status.set('현재 처리 단계 후 학습을 중단합니다.')
    bar=ttk.Frame(window);bar.pack(pady=14)
    for label,fn in [('통합 결과 보기',open_report),('같은 자료로 통합학습',retrain),('수정자료 가져와 학습',feedback),('학습 중단',cancel)]:
        ttk.Button(bar,text=label,command=fn).pack(side='left',padx=4)
    def poll():
        nonlocal process,log_handle,poll_job
        if process is not None and process.poll() is not None:
            code=process.returncode
            log_handle.close();log_handle=None;process=None
            if code:
                status.set(f'작업 실패 · 로그: {job_output.with_suffix(".log")}')
            else:
                if job_kind=='neural' and (job_output/'result.json').exists():
                    pointer['latest_result']=str(job_output)
                    pointer_path.write_text(json.dumps(pointer,ensure_ascii=False,indent=2),encoding='utf-8')
                    status.set('통합학습 완료 · 결과 보기에서 기존 콤마와 검증 오차를 확인하세요.')
                elif job_kind=='feedback' and (job_output/'training/training-result.json').exists():
                    r=json.loads((job_output/'training/training-result.json').read_text(encoding='utf-8'))
                    status.set(r.get('activation',{}).get('note',r.get('note','누적학습 완료'))+' · 통합 주행모델에는 별도 검증이 필요합니다.')
                else:status.set('작업 종료 · 중단 여부와 상세 로그를 확인하세요.')
        poll_job=window.after(200,poll)
    def close():
        if process is not None and process.poll() is None:
            status.set('학습 중입니다. 중단 버튼을 누른 뒤 작업 종료를 기다려 주세요.')
            return False
        if poll_job is not None:window.after_cancel(poll_job)
        window.destroy()
        return True
    window.close=close
    window.protocol('WM_DELETE_WINDOW',close)
    poll()
    return window
