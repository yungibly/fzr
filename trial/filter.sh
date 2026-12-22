#!/bin/bash
# filter.sh FILE ROUNDS FZR FZF: whole runs of --filter, from start to the last byte, taking turns; best and median in ms.
python3 - "$@" <<'P'
import subprocess,sys,time,statistics
f,n,a,b=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
print(f"{'query':20}{'fzr':>16}{'fzf':>18}{'ratio':>8}   same output")
for q in ['a','src','chrbrowsui','webkitlayouttest','zzzzqqq',"'test .rs$ !target"]:
    t={a:[],b:[]}; out={}
    for i in range(n):
        for p in ((a,b),(b,a))[i%2]:
            s=time.perf_counter(); r=subprocess.run([p,'--filter',q],stdin=open(f),stdout=subprocess.PIPE).stdout; t[p].append((time.perf_counter()-s)*1000); out[p]=hash(r)
    m={p:statistics.median(t[p]) for p in t}
    print(f"{q:20}{min(t[a]):7.0f}/{m[a]:5.0f} ms{min(t[b]):9.0f}/{m[b]:5.0f} ms{m[b]/m[a]:7.1f}x   {out[a]==out[b]}")
P
