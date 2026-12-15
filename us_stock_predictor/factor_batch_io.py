"""Bounded retries for Windows readers/antivirus briefly holding batch files.

Atomic replacement is retained; never fall back to truncating the destination.
Only access/sharing errors are retried. Invalid JSON, disk-full and invalid
paths must still fail explicitly. No dependency or network access.
"""
from pathlib import Path
import os,tempfile,time

RETRY_DELAYS=(.02,.05,.10,.20,.40,.80)

def _retry(operation):
    for attempt in range(len(RETRY_DELAYS)+1):
        try:return operation()
        except PermissionError as exc:
            if getattr(exc,'winerror',None) not in (None,5,32,33) or attempt==len(RETRY_DELAYS):raise
            time.sleep(RETRY_DELAYS[attempt])

def replace(source,target):
    return _retry(lambda:os.replace(source,target))

def read_text(path,encoding='utf-8'):
    return _retry(lambda:Path(path).read_text(encoding=encoding))

def read_bytes(path):
    return _retry(lambda:Path(path).read_bytes())

def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.batch_',suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as stream:
            stream.write(text);stream.flush();os.fsync(stream.fileno())
        replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
