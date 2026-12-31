"""Offline audit of a C3-Edit itemized review and its stopping decision.

This checks the recorded evidence, not the images' visual quality. Input is
a review.json and its per-case rounds directory. For each Bnnn, sent.json
provides case, label and id. A valid attempt has native.png and receipt.json
with case, id, state and native (SHA-256). An attempt without an image has
hold.json instead. This offline adapter takes the hold classification as
given. It omits administrative approvals and never submits or changes a run.
"""
import argparse
import hashlib
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def text(x):
    return isinstance(x, str) and bool(x.strip())


# Original adaptive decision function, with indentation expanded.
def decide(n,valid,x,pick,more=False):
    need(type(n)==int and 0<=n<=100,'100 attempts')
    if more:
        need(n<100,'budget')
        if n>=51:
            p=x.get('continue_after',{}).get('B%03d'%n,{})
            need(all(text(p.get(t)) for t in ('problem','potential','expected')),'record specific breakthrough potential')
        return
    need(pick in valid and pick==x['selected_round'] and text(x['decision']),'single reviewed choice')
    z=x['rounds'][pick];bad={k for k,a in z['items'].items() if a['status']!='通过' or a['uncertain']}
    need(isinstance(x['remaining'],list) and set(x['remaining'])==bad,'remaining must include all failures and doubts')
    reason=x['stop_reason']
    if not bad and not z['critical_error']:
        need(reason=='completed','fully met');return
    need(n>=16 and reason==('budget_exhausted' if n==100 else 'stop_loss'),'not eligible / wrong reason')
    v=x['stop_loss']
    need(all(text(v.get(t)) for t in ('defects','review','cost','best_basis','stagnation')),'stop loss evidence')
    if n<=30:
        need(v['basis']=='minor' and v['minor_only'] is True and v['critical_missing_or_uncertain'] is False and not z['critical_error'],'minor noncritical only')
    elif n<=50:
        seq=sorted(set(valid)-{'B000'})[-15:]
        need(v['basis']=='plateau' and len(seq)==15 and [r['round'] for r in v['history']]==seq,'last 15 visual rounds')
        for r in v['history']:
            need(r['improved'] is False and text(r['evidence']) and r['best'] in valid and r['best']<r['round'],'same-standard prior best evidence')
    elif n<100:need(v['basis']=='no_potential' and text(v['why_no_potential']),'potential evidence')
    else:need(v['basis']=='budget','budget evidence')


def audit(record, b, next_label=None, seal=None):
    x = read(record)
    labels = sorted(p.parent.name for p in b.glob('B*/sent.json'))
    n = len(labels) - 1
    need(0 <= n <= 100 and labels == [f'B{i:03d}' for i in range(n+1)], 'attempt accounting')
    need(all(i.parent.name in labels for pattern in ('B*/native.png','B*/receipt.json','B*/hold.json')
             for i in b.glob(pattern)), 'unbound prior round')
    k = read(b / 'B000' / 'sent.json')['case']
    need(text(k), 'missing case')
    if next_label is not None:
        need(next_label == f'B{n+1:03d}' and n < 100, 'wrong next label or budget')
        need(not any(p.exists() for p in (record.parent / 'choice.json', b / 'REPLAY/sent.json',
                                          b / 'REPLAY/choice.json')) and seal is None, 'selection locked')
    req = x['requirements']
    need(isinstance(req,dict) and req and all(text(key) and text(v) for key,v in req.items()),'requirements')
    valid=set()
    for label in labels:
        d=b/label
        if (d / 'hold.json').exists():
            need(not any((d / p).exists() for p in ('native.png', 'receipt.json')), 'hold has output')
            continue
        need((d/'receipt.json').is_file(),'pending original key '+label+'; status/fetch only')
        need(label in x['rounds'],'inspect and log '+label+' before submission')
        v=read(d/'receipt.json');z=x['rounds'][label]
        sent=read(d/'sent.json')
        need(sent['case']==k and sent['label']==label and v['id']==sent['id'] and v['case']==k,'wrong receipt '+label)
        need(v['state']=='done' and z['sha256']==sha(d/'native.png')==v['native'],'native '+label)
        need(set(z['items'])==set(req) and all(text(z.get(t)) for t in ('preservation','global','regression')) and type(z['critical_error']) is bool,'coverage '+label)
        for key,a in z['items'].items():
            need(a['status'] in ('通过','未通过','存疑') and text(a['evidence']) and type(a['uncertain']) is bool,'item '+key)
            if a['uncertain'] or a['status']=='存疑':need(text(a.get('zoom')),'zoom '+key)
        valid.add(label)
    need(valid == set(x['rounds']) and 'B000' in valid, 'unmatched or absent review')
    pick = x.get('selected_round')
    decide(n, sorted(valid), x, pick, next_label is not None)
    for target in (record.parent / 'choice.json', seal):
        if target is not None and (target.exists() or target == seal):
            t = read(target)
            need(t['case_id'] == k and t['selected_round'] == pick and
                 t['selected_sha256'] == x['rounds'][pick]['sha256'] and
                 t['research_rounds'] == n and t['stop_reason'] == x['stop_reason'], 'choice lock')
    return dict(attempts_after_native=n, valid_images=len(valid),
                reviewed_items=len(valid)*len(req), selected=pick, next_label=next_label)


def self_test():
    """Exercise the original boundary cases, including an invalid attempt at B022."""
    res=[]
    def test(name,yes,fn,*args):
        try:fn(*args);ok=True
        except (ValueError,KeyError,TypeError,IndexError):ok=False
        need(ok==yes, name)
        res.append(name)
    def label(n):return f'B{n:03d}'
    for n in [0,1,15,16,30,31,50,51,99,100]:
        valid=[label(i) for i in range(n+1) if i!=22]
        z=dict(items={'a':dict(uncertain=False,status='通过')},critical_error=False)
        x=dict(rounds={'B000':z},remaining=[],stop_reason='completed',decision='basis',selected_round='B000')
        def attempt(tag,want,more=False):test(str(n)+'-'+tag,want,decide,n,valid,x,'B000',more)
        attempt('complete',True)
        z['items']['a']['uncertain']=True;attempt('doubt',False)
        x.update(remaining=['a'],stop_reason='stop_loss' if n<100 else 'budget_exhausted')
        v=x['stop_loss']=dict(defects='a',review='r',cost='c',best_basis='p',stagnation='s',minor_only=True,critical_missing_or_uncertain=False,basis='minor')
        attempt('minor',16<=n<=30)
        z['critical_error']=True;attempt('critical minor',False);z['critical_error']=False
        if 31<=n<=50:
            v.update(basis='plateau',history=[dict(round=l,best='B000',improved=False,evidence='observed') for l in valid[-15:]])
            attempt('plateau',True);v['history'][-1]['improved']=True;attempt('improved',False)
            v['history'].pop();attempt('short',False)
        if 51<=n<100:
            v.update(basis='no_potential',why_no_potential='none');attempt('stop',True)
        if n==100:
            v['basis']='budget';attempt('budget',True)
        attempt('more',n<51,True)
        x['continue_after']={label(n):dict(problem='a',potential='b',expected='c')};attempt('more with proof',n<100,True)
    print(f'Passed {len(res)} adaptive decision tests.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', type=Path)
    p.add_argument('--rounds', type=Path)
    p.add_argument('--before-submit', metavar='Bnnn', help='Check a proposed next attempt')
    p.add_argument('--seal', type=Path, help='Also compare the locked selection and attempt count')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.record or not args.rounds:
        p.error('Supply --record and --rounds, or --self-test.')
    print(json.dumps(audit(args.record, args.rounds, args.before_submit, args.seal)))


if __name__ == '__main__':
    main()
