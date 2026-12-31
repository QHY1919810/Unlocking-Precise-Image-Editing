"""Regenerate the three published-score tables using standard Python 3.10+."""
from summarize import load, macro
from pathlib import Path
from statistics import mean

CATEGORIES = {
    'geometric':'translation rotation reflection scaling shearing',
    'structural':'construction removal copying border cropping',
    'color':'recolor flood_fill blending gradient point_operations',
    'symbolic':'comparison ordering pattern counting legend'
}

def row(*cells):
    return ' & '.join(cells) + r'\\'
def fmt(a):
    return f'{a:.2f}'
def published():
    full=load('published-ve')
    V=load('veriedit')
    assert len(full)==11 and len(V)==177
    out=[]
    for r in full:
        out.append(row(r['model'],r['cell_mean_H'],r['case_mean_H']))
    out.append(r'\midrule\multicolumn{3}{@{}l}{\emph{This study, 177 cases from 100 assets}}\\')
    for k,title in [('native','Native Qwen-2511'),('selected','Our procedure')]:
        out.append(row(title,fmt(macro(V,k)),fmt(mean(float(x[k]) for x in V))))
    yield 've',out

    full=load('published-pb')
    P=load('paintbench')
    assert len(full)==11 and len(P)==293
    out=[]
    for r in full:
        out.append(row(r['model'],*[r[k] for k in CATEGORIES],r['mIoU']))
    out.append(r'\midrule\multicolumn{6}{@{}l}{\emph{This study, 293 cases across the same 20 tasks}}\\')
    for k,title in [('native','Native Qwen-2511'),('selected','Our procedure')]:
        cats=[]
        for cat,ops in CATEGORIES.items():
            sub=[x for x in P if x['group'] in ops.split()]
            assert len(set(x['group'] for x in sub))==5
            cats.append(macro(sub,k))
        assert abs(mean(cats)-macro(P,k))<1e-9
        out.append(row(title,*map(fmt,cats),fmt(macro(P,k))))
    yield 'pb',out

    full=load('published-c3')
    C=load('c3edit')
    assert len(full)==21 and len(C)==54
    out=[]
    for i,r in enumerate(full):
        if i in (7,17):out.append(r'\addlinespace[4pt]')
        out.append(row(r['model'].replace('C3-Edit Agent',r'\ce{} Agent'),
            *[r[level+'_'+metric] for level in ['hard','extreme','overall'] for metric in ['ISR','SIA','TAP']]))
    out.append(r'\midrule\multicolumn{10}{@{}l}{\emph{This study, 30 Hard and 24 Extreme cases only}}\\')
    cells=[]
    for level in ['Hard','Extreme']:
        sub=[r for r in C if r['level']==level]
        cells.extend([fmt(mean(float(x[m]) for x in sub)*fac) for m,fac in [('isr',100),('sia',100),('tap',1)]])
    out.append(row('Our procedure',*cells,'---','---','---'))
    yield 'c3',out

if __name__=='__main__':
    for key,rows in published():
        text='\n'.join(rows)+'\n'
        print(text)
        Path(__file__).with_name('ref-'+key+'.tex').write_text(text,encoding='utf-8')
