"""Validate A100 templates or check alignment of a separately filled-in board CSV."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from math import isfinite
from pathlib import Path
import re

TABLES=Path(__file__).resolve().parent/"results"/"tables"
FUTURE=("gh200","rtx6000_ada")
LEDGER={"kernels":1483,"models":281,"review":884,"later_models":314,"sequences":324,
        "framework":1800,"neighbors":4910,"light":1224,"greedy":210,
        "triplets":2835,"unit_dispatch":2112,"rms_model":304,
        "coat":10740,"unflagged":160,"light_clock":5076,"bags":968,"segments":1145}
SNAPSHOT=("kernels","models","review","later_models","sequences","framework","neighbors","light","greedy")


def expect(condition,message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader=DictReader(f)
        fields=reader.fieldnames
        expect(fields and "fingerprint" in fields and len(fields)==len(set(fields)),f"{path} header")
        index={}
        for i,t in enumerate(reader,2):
            expect(None not in t and None not in t.values(),f"{path} row {i} incomplete")
            key=t["fingerprint"]
            expect(re.fullmatch("[a-f0-9]{64}",key),f"{path} row {i} bad key")
            expect(key not in index,f"{path} row {i} repeated key")
            index[key]=t
    return fields,index


def fields_for(header,board):
    return {s[len(board)+1:] for s in header if s.startswith(board+"_")}


def template(file,n):
    header,data=read(file)
    expect(len(data)==n,f"{file.name} has {len(data)} rows, expected {n}")
    items=fields_for(header,"a100")
    expect("valid" in items and all(fields_for(header,b)==items for b in FUTURE),f"{file.name} unmatched columns")
    blank=[f"{b}_{k}" for b in FUTURE for k in items]
    for key,t in data.items():
        expect(t["a100_valid"] in ("0","1"),f"{file.name} {key} missing A100 disposition")
        expect(all(not t[k] for k in blank),f"{file.name} {key} future observations in template")
    return header,data


def aligned(header,data,path,board):
    fields,candidates=read(path)
    expect(board in FUTURE,"unknown board")
    expect(set(header)==set(fields),f"{path} columns differ from template")
    expect(data.keys()==candidates.keys(),f"{path} changed, missing or extra keys")
    lock=[k for k in header if not k.startswith(board+"_")]
    writable=[k for k in header if k.startswith(board+"_")]
    result=Counter()
    for key,row in candidates.items():
        start=data[key]
        expect(all(row[x]==start[x] for x in lock),f"{path} {key} altered metadata or reference")
        if not any(row[k] for k in writable):
            result["missing"]+=1
            continue
        valid=row[board+"_valid"]
        expect(valid in ("0","1"),f"{path} {key} needs a valid flag")
        for col in writable:
            v=row[col]
            if v and "ratio" in col:
                # later_transfer.summarize reports 100 * (new - first) / base here.
                signed=path.name=="device_later_models.csv" and col==board+"_extra_ratio"
                expect(isfinite(float(v)) and (signed or float(v)>0),f"{path} {key} invalid ratio")
        result["valid" if valid=="1" else "failed"]+=1
        if start["a100_valid"]==valid=="1":
            result["both_valid"]+=1
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--a100",action="store_true",help="Check the nine tables in the A100 closeout snapshot")
    p.add_argument("--board",choices=FUTURE)
    p.add_argument("--compare",type=Path,help="One copied device_*.csv with the original name")
    args=p.parse_args()
    if bool(args.board)!=bool(args.compare):
        p.error("Use --compare and --board together")
    names={f"device_{k}.csv":LEDGER[k] for k in (SNAPSHOT if args.a100 else LEDGER)}
    if args.compare:
        path=args.compare
        expect(path.name in names,"unknown file")
        canonical=TABLES/path.name
        expect(not path.samefile(canonical),"use a separate copy")
        counts=aligned(*template(canonical,names[path.name]),path,args.board)
        print(path.name,args.board,dict(counts))
        return
    expect({f.name for f in TABLES.glob("device_*.csv")}==set(names),"unexpected or missing device table")
    for name,n in names.items():
        _,rows=template(TABLES/name,n)
        print(name,n,"A100 valid",sum(t["a100_valid"]=="1" for t in rows.values()))
    print(len(names),"tables,",sum(names.values()),"keys, no measurements entered for GH200 or RTX 6000 Ada")


if __name__=="__main__":
    main()
