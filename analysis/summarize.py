"""Recompute equal-group paired summaries and leave-one-unit-out checks from the provided CSV files. Standard Python 3.10+."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict
import csv
base=Path(__file__).resolve().parent
def load(name):
    with (base/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def macro(rows,col):
    groups=defaultdict(list)
    for row in rows:
        if row[col]!='':groups[row['group']].append(float(row[col]))
    return mean(map(mean,groups.values()))
def pair(rows,left='native',right='selected'):
    a,b=macro(rows,left),macro(rows,right)
    return a,b,b-a
def show(rows):
    w=sum(float(row['selected'])>float(row['native']) for row in rows)
    t=sum(float(row['selected'])==float(row['native']) for row in rows)
    return len(rows),*map(lambda x:round(x,4),pair(rows)),w,t,len(rows)-w-t
def all_results():
    for name,end,unit in [('veriedit',3,'asset'),('paintbench',6,'case_id')]:
        rows=load(name)
        print(name,'N native selected gain wins ties losses')
        print('all',show(rows))
        print('early',show([x for x in rows if int(x['batch'])<=end]))
        print('later',show([x for x in rows if int(x['batch'])>end]))
        loo=[pair([x for x in rows if x[unit]!=u])[2] for u in sorted(set(x[unit] for x in rows))]
        print('units, min and max leave-one-out gain',len(loo),min(loo),max(loo))
        for col in rows[0]:
            if col.startswith('selected_') and col!='selected_sha256':
                print(col,pair(rows,col.replace('selected_','B000_' if name=='veriedit' else 'baseline_'),col))
        for col in ['native_s','extra_s','replay_s','extra_timed','attempts','byte_replay']:
            vals=[float(x[col]) for x in rows if x[col]!='']
            print(col,'n, sum, mean, median',len(vals),sum(vals),mean(vals),median(vals))
        print('Zero scores, native and selected',*[sum(float(x[k])==0 for x in rows) for k in ['native','selected']])
        for g in sorted(set(x['group'] for x in rows)):
            print(g,show([x for x in rows if x['group']==g]))
    c=load('c3edit')
    for name in ['Hard','Extreme','All']:
        rows=[x for x in c if name=='All' or x['level']==name]
        print(name,len(rows),*[mean(float(x[k]) for x in rows if x[k]!='') for k in ['isr','sia','tap','psnr','ssim']])
    if not (base/'pixels.csv').exists():return
    rows=load('pixels')
    print('Number without reference edit:',sum(float(x['edit_fraction'])==0 for x in rows))
    for col in rows[0]:
        if col.startswith('selected_'):
            print(col,'N, group means and difference',sum(x[col]!='' for x in rows),pair(rows,col.replace('selected_','native_'),col))
if __name__=='__main__':all_results()
