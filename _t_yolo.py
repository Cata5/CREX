from pathlib import Path
import itertools
from collections import Counter, defaultdict

CLS = ['arithmetic_selection','brightness_discrimination','color_discrimination','geometric_shape',
       'hollow_pattern','inverted_letter','rotated_letter','sequential_letter','vowel_selection']
stat = defaultdict(lambda: {'n':0,'areas':[],'per_img':Counter()})
files = list(Path('yolo/yolo_formatted/labels/train').glob('*.txt'))
print('label files:', len(files))
for lbl in files:
    lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
    if not lines: continue
    c = CLS[int(lines[0][0])]
    stat[c]['n'] += 1
    stat[c]['per_img'][len(lines)] += 1
    for p in lines:
        stat[c]['areas'].append(float(p[3])*float(p[4]))
print(f"{'class':26} {'imgs':>5} {'boxes/img':>10} {'mean area':>10} {'min':>8} {'max':>8}")
for c in CLS:
    s = stat.get(c)
    if not s: print(f'{c:26} (absent)'); continue
    a = s['areas']
    print(f"{c:26} {s['n']:5} {sum(k*v for k,v in s['per_img'].items())/s['n']:10.1f} {sum(a)/len(a):10.4f} {min(a):8.4f} {max(a):8.4f}")
