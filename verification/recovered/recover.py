from pathlib import Path
import hashlib,tarfile,csv,json,io,collections
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/'results/eq_out'
D=R
def read(f):
    with (HERE/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(f,rows):
    with (HERE/f).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
