"""Recompute descriptive summaries of the frozen experiment chains. Python 3.10+."""
from collections import Counter
from pathlib import Path
import csv

root = Path(__file__).resolve().parent

def load(stem):
    with (root/(stem+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def total(rows, col):
    return sum(int(r[col]) for r in rows)

paired = load('revisions')
for b in ('veriedit','paintbench'):
    group = [x for x in paired if x['benchmark']==b]
    items = {x['case_id']:x for x in load(b)}
    assert len(group) == len(items) == len({r['case_id'] for r in group})
    for x in group:
        y = items[x['case_id']]
        assert x['selected']==y['round'] and x['attempts']==y['attempts']
        valid = [i for i,s in enumerate(x['states'].split('/')) if s in ('done','recovered_original')]
        assert valid[0] == 0 and len(valid)-1 == int(x['valid_revisions'])
        assert max(0,len(valid)-2) == int(x['transitions'])
        assert max(valid)==int(x['last_valid'][1:])
    print(b, len(group), 'attempts', total(group,'attempts'), 'images', total(group,'valid_revisions'))
    print('valid revision count (2 denotes >=2)', Counter(min(int(x['valid_revisions']),2) for x in group))
    print('selected earlier',sum(x['selected']<x['last_valid'] for x in group))
n,code,prompt,both = [total(paired,key) for key in ['transitions','ast_changes','prompt_changes','both']]
print('transitions, AST changed with fixed prompt, prompt changed with fixed AST, both, neither',n,code-both,prompt-both,both,n-code-prompt+both)
print('unchanged request excluding id', n-total(paired,'request_changes'))
sub = load('complex_review')
ids = {int(x['seq']):x for x in load('c3edit') if int(x['seq'])>24}
assert len(sub)==len(ids)==32 and len(set(x['seq'] for x in sub))==32
for r in sub:
    orig = ids[int(r['seq'])]
    assert orig['id']==r['id'] and orig['selected_round']==r['selected']
    assert int(r['checklists']) == int(r['valid_receipts'])+1
    assert int(r['checklists'])*int(r['requirements']) == int(r['item_entries'])
    assert int(r['retained_earlier']) == int(r['selected'] < r['last_valid'])
print('complex (later cases)', {k:total(sub,k) for k in ('attempts','valid_receipts','requirements','checklists','item_entries','retained_earlier')})
print('stopping',Counter((x['stop'],x['basis']) for x in sub))
print('chart margin counts',[(x['stage'],int(x['below_230'])) for x in load('chart_margins')])
print('self-review trace for item 1187',[(int(x['attempt']),int(x['passed'])) for x in load('review_trace')])
