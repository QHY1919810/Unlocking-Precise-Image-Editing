"""Check the examples and supplementary time totals with Python 3.10+."""
from pathlib import Path
from statistics import mean
import csv

def rows(name):
    with Path(__file__).with_name(name + ".csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

complex_cases = {r["id"]: r for r in rows("c3edit")}
paired = {r["case_id"]:r for name in ("paintbench","veriedit") for r in rows(name)}
panels = rows("example_panels")
assert len(panels)==34
seen = {}
for pane in panels:
    key = pane["case"], pane["stage"]
    assert seen.setdefault(key, pane["sha256"]) == pane["sha256"]
    l,t,r,b = map(int,pane["extent"].split())
    assert 0<=l<r<=1280 and 0<=t<b<=960
    if pane["case"] in paired:
        case = paired[pane["case"]]
        if pane["stage"] != "input":
            field = {"B000":"baseline_sha256",case["round"]:"selected_sha256"}[pane["stage"]]
            assert case[field] == pane["sha256"]
checks = {(r["id"],r["stage"]):r for r in rows("example_checks")}
for case_id in dict.fromkeys(p["case"] for p in panels):
    if case_id in complex_cases:
        r = complex_cases[case_id]
        pick = r["selected_round"]
        chk = checks[(case_id,pick)]
        ops = [op for op in rows("example_operations") if op["id"]==case_id]
        assert [int(op["index"]) for op in ops]==list(range(1,int(r["total"])+1))
        assert all(op["stage"]==pick and op["answer"] in ("Yes","No") for op in ops)
        assert sum(op["answer"]=="Yes" for op in ops)==int(r["yes"])
        assert (case_id,pick) in seen
        print("C3-Edit", case_id, pick, "self",chk["self_passed"],chk["self_total"],
              "independent",r["yes"],r["total"],"TAP",r["tap"])
    else:
        r = paired[case_id]
        print(case_id, r["round"], "native", r["native"], "selected", r["selected"])
for pilot in (True,False):
    sub = [r for r in complex_cases.values() if (int(r["seq"])<=24)==pilot]
    print("Pilot" if pilot else "Later", len(sub),"ISR",100*mean(float(x["isr"]) for x in sub),
          "strict successes",sum(int(x["sia"]) for x in sub))
extra = sum(float(r["extra_s"]) for r in rows("veriedit"))
recovered = sum(float(r["wall_s"]) for r in rows("recovered_time"))
print("VeriEdit extra hours, standard, recovered, combined", extra/3600,recovered/3600,(extra+recovered)/3600)
