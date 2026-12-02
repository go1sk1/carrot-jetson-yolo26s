"""Find local route segments without following symlinks or Windows junctions."""
import os
import re
import stat
from pathlib import Path


def linked(path):
    info = Path(path).lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def find_log(video):
    video = Path(video)
    match = re.fullmatch(r'(.+--\d+)--(?:qcamera|fcamera)\.[^.]+', video.name)
    nested = re.fullmatch(r'(?:qcamera|fcamera)\.[^.]+', video.name) and re.fullmatch(r'.+--\d+', video.parent.name)
    if not match and not nested:
        return None
    for suffix in ('.zst', '.bz2', ''):
        path = video.parent/(('rlog' if nested else match[1]+'--rlog')+suffix)
        if path.exists() and not linked(path) and path.is_file():
            return path.absolute()
    return None


def scan_folder(directory):
    root = Path(directory).absolute()
    if root.drive.lower() == 'd:':
        raise ValueError('D 드라이브는 사용하지 않습니다.')
    for parent in [root, *root.parents]:
        if linked(parent):
            raise ValueError('링크·정션 폴더는 선택할 수 없습니다.')
    if not root.is_dir():
        raise ValueError('영상과 rlog가 들어 있는 폴더를 선택하세요.')
    stack, candidates = [root], {}
    while stack:
        folder = stack.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                if linked(entry.path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                    continue
                path = Path(entry.path)
                if path.suffix.lower() not in {'.ts','.mp4','.hevc','.mkv','.avi','.mov'}:
                    continue
                match = re.fullmatch(r'(.+)--(\d+)--(qcamera|fcamera)\.[^.]+', path.name)
                if not match and re.fullmatch(r'(?:qcamera|fcamera)\.[^.]+', path.name):
                    match = re.fullmatch(r'(.+)--(\d+)--(qcamera|fcamera)\.[^.]+', path.parent.name+'--'+path.name)
                if match:
                    key = (str(path.parent.parent if path.name.startswith(('qcamera.','fcamera.')) else path.parent), match[1], int(match[2]))
                    priority = 0 if match[3] == 'qcamera' else 1
                else:
                    if re.search(r'--(?:e|d)camera\.',path.name): continue
                    key, priority = (str(path.parent),path.name,-1), 2
                if key not in candidates or priority < candidates[key][0]:
                    candidates[key] = (priority,path)
    return [{'video':path,'rlog':find_log(path)} for _, (_,path) in sorted(candidates.items())]
