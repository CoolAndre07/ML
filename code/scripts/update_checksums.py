"""Refresh exact-byte hashes after intentional changes to tracked repository files."""
from pathlib import Path
import hashlib, json, subprocess

ROOT=Path(__file__).resolve().parents[2]
paths=subprocess.check_output(['git','-C',str(ROOT),'ls-files','--cached','-z']).decode('utf-8').split('\0')
hashes={}
for rel in sorted(set(filter(None,paths))):
    if rel=='SHA256SUMS.json':continue
    p=ROOT/rel
    if not p.is_file():
        raise RuntimeError(f'Tracked file is missing; stage its removal first: {rel}')
    hashes[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
with (ROOT/'SHA256SUMS.json').open('w',encoding='utf-8',newline='\n') as f:
    json.dump(hashes,f,indent=2,ensure_ascii=False)
    f.write('\n')
print(f'Updated checksums for {len(hashes)} tracked files.')
