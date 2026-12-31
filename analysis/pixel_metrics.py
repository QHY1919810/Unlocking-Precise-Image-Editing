"""Post hoc pixel diagnostics on aligned arrays. Requires NumPy."""
import numpy as np

def boundary(m):
    # Inner boundary with zero padding, 8-neighbour square.
    a=np.pad(m,1)
    return m & ~np.logical_and.reduce([a[i:i+m.shape[0],j:j+m.shape[1]] for i in range(3) for j in range(3)])
def dilate(m):
    a=np.pad(m,1)
    return np.logical_or.reduce([a[i:i+m.shape[0],j:j+m.shape[1]] for i in range(3) for j in range(3)])
def score_pair(I,A,O,delta_in,delta_gt):
    edit=np.any(I!=A,axis=2)
    same=np.all(O==A,axis=2)
    denom=edit.sum()
    assert 0<=denom<=edit.size
    result=dict(edit_fraction=edit.mean(),exact_edit=same[edit].mean() if denom else None,exact_keep=same[~edit].mean() if denom<edit.size else None,
        exact_iou=same[edit].sum()/(denom+(~same[~edit]).sum()) if denom else None,perfect=int(same.all()))
    for t in (2,5,10):
        a=boundary(delta_gt>t)
        b=boundary(delta_in>t)
        for r in (0,1):
            prec=(b & (dilate(a) if r else a)).sum()/max(1,b.sum())
            rec=(a & (dilate(b) if r else b)).sum()/max(1,a.sum())
            result[f'f{t}r{r}']=2*prec*rec/(prec+rec) if prec+rec else 0.
        result[f'ref{t}']=int(a.sum())
    return result

def measure(source,reference,output,rgb_to_lab):
    """Use the PaintBench color conversion on the normalized answer grid."""
    if source.shape != reference.shape or source.shape != output.shape:
        raise ValueError("Inputs must be on the same grid")
    def de(x,y):
        return np.sqrt(((x-y)**2).sum(axis=-1))
    a,b,c = (rgb_to_lab(x) for x in [source,reference,output])
    result = score_pair(source,reference,output,de(a,c),de(a,b))
    for t in [2,5,10]:
        if not result[f'ref{t}']:
            for r in [0,1]:
                result[f'f{t}r{r}']=None
    return result

def yellow(rgb,t=220):
    """Measure on the unpadded native grid, with no resampling."""
    r,g,b=rgb[:,:,:3].transpose(2,0,1)
    y,x=np.where((r>=t)&(g>=t)&(b<=255-t))
    return [len(x),float(x.mean()),int(x.max()-x.min()+1),float(x.min()+x.max())/2]
