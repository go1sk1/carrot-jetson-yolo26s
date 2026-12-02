"""Road/lane brushes in the existing editor; untouched pixels stay ignored (255)."""
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

from .core import sha256
from .learning_events import write_json


class MaskEditor:
    def __init__(self,editor,host):
        self.editor=editor;self.mode=tk.StringVar(value='객체 상자');self.brush=tk.IntVar(value=18)
        self.cache={};self.seeds={};self.last=None;self.stroke=False
        self.folder=editor.directory/'mask-labels'
        ttk.Label(host,text='편집 대상 · 도로/차선은 붓으로 수정').pack(anchor='w',pady=(8,0))
        combo=ttk.Combobox(host,state='readonly',textvariable=self.mode,
             values=['객체 상자','도로 칠하기','도로 지우기','차선 칠하기','차선 지우기'])
        combo.pack(fill='x');combo.bind('<<ComboboxSelected>>',lambda _:editor.render())
        ttk.Scale(host,from_=2,to=100,variable=self.brush).pack(fill='x')
        ttk.Button(host,text='현재 도로/차선 초안을 모두 정답으로 확인',command=self.confirm).pack(fill='x')
        ttk.Label(host,text='붓을 놓으면 자동 저장 · 칠하지 않은 곳은 학습 제외\n전체 확인은 화면의 두 초안을 검토한 뒤 사용').pack(anchor='w')

    def arrays(self):
        import numpy as np
        e=self.editor;i=e.frame()['index'];h,w=e.frame()['height'],e.frame()['width']
        if i not in self.cache:
            # Strokes are saved on release; never retain an entire long video in RAM.
            if len(self.cache)>=4:
                oldest=next(iter(self.cache));self.cache.pop(oldest);self.seeds.pop(oldest)
            path=self.folder/f'{i:06d}.npz'
            if path.is_file():
                with np.load(path,allow_pickle=False) as z:self.cache[i]=z['labels'].copy()
            else:self.cache[i]=np.full((2,h,w),255,np.uint8)
            seed=[]
            for label in ('road','lane'):
                p=e.directory/'masks'/f'{i:06d}-{label}.png'
                m=e.cv2.imread(str(p),e.cv2.IMREAD_GRAYSCALE) if p.is_file() else None
                seed.append(m>127 if m is not None else np.zeros((h,w),bool))
            self.seeds[i]=np.stack(seed)
            if self.cache[i].shape!=(2,h,w) or not np.isin(self.cache[i],[0,1,255]).all():raise ValueError('Invalid saved road labels')
        return self.cache[i],self.seeds[i]

    def overlay(self,picture):
        if self.mode.get()=='객체 상자':return picture
        import numpy as np
        labels,seed=self.arrays();img=np.array(picture).copy()
        visible=np.where(labels==255,seed,labels==1)
        for mask,color in zip(visible,([30,210,90],[255,220,20])):
            img[mask]=(img[mask]*.65+np.array(color)*.35).astype(np.uint8)
        return self.editor.Image.fromarray(img)

    def handle(self,phase,event):
        if self.mode.get()=='객체 상자':return False
        e=self.editor;e.playing=False
        labels,_=self.arrays();layer=0 if self.mode.get().startswith('도로') else 1
        point=tuple(round(v) for v in e.point(event));value=0 if '지우기' in self.mode.get() else 1
        if phase=='press':self.last=point;self.stroke=True
        if self.stroke:
            e.cv2.line(labels[layer],self.last,point,value,max(2,int(self.brush.get())))
            e.cv2.circle(labels[layer],point,max(1,int(self.brush.get())//2),value,-1)
            self.last=point;e.render()
        if phase=='release' and self.stroke:self.stroke=False;self.save()
        return True

    def save(self):
        import numpy as np
        e=self.editor;i=e.frame()['index'];labels,_=self.arrays()
        image=e.directory/'images'/f'{i:06d}.jpg'
        if not image.is_file():
            # Existing offline analyses can also become reviewed segmentation data.
            self.folder.mkdir(exist_ok=True)
            image=self.folder/f'{i:06d}-image.png'
            if not image.is_file():
                from .mask_training import original_frame
                if not e.cv2.imwrite(str(image),original_frame(Path(e.source.get()),e.frame())):
                    raise OSError('원본 장면 저장 실패')
        self.folder.mkdir(exist_ok=True);target=self.folder/f'{i:06d}.npz'
        with target.with_suffix('.pending').open('wb') as stream:np.savez_compressed(stream,labels=labels)
        target.with_suffix('.pending').replace(target)
        write_json(target.with_suffix('.json'),{'schema':'sidevision-road-label-v1','image':str(image.resolve()),
                   'image_sha256':sha256(image),'labels_sha256':sha256(target),'split':e.split.get(),
                   'route_id':e.meta.get('route_id') or e.meta['source_identity'],'frame':i,
                   'origin':'human_pixels','changed_utc_s':time.time()})
        e.message.set('도로·차선 자동 저장 완료 · 수정 완료 버튼으로 누적학습합니다.')

    def confirm(self):
        labels,seed=self.arrays()
        # Preserve already corrected pixels when approving the remaining draft.
        labels[labels==255]=seed[labels==255].astype('uint8');self.save();self.editor.render()
