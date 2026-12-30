#!/usr/bin/env python3
"""N chats that each already hold ~T tokens, all decoding at once. usage: conc_loaded.py label url N T out
Phase 1 fills every chat (1 token out, 4 at a time); phase 2 sends all N together, 512 forced tokens each."""
import json,sys,time,uuid,random,urllib.request
from concurrent.futures import ThreadPoolExecutor
L,U,N,T,OUT=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
W="river stone window garden market train letter winter copper engine silver forest candle bridge harbor violin pepper mirror ladder planet".split()
def prompt(i):
    r=random.Random(uuid.uuid4().hex); return f"[{uuid.uuid4().hex}] Notes: "+" ".join(r.choice(W) for _ in range(T))+"\n\nIgnore the notes. Write a long, detailed story about a lighthouse keeper's eventful week."
def call(p,mt):
    b={"model":"nano","stream":True,"max_tokens":mt,"temperature":0.7,"ignore_eos":True,"chat_template_kwargs":{"enable_thinking":False},"stream_options":{"include_usage":True},"messages":[{"role":"user","content":p}]}
    q=urllib.request.Request(U+"/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    t0=time.time(); st=[]; tm={}; us={}
    with urllib.request.urlopen(q,timeout=1800) as r:
        for l in r:
            l=l.strip()
            if not l.startswith(b"data:") or l==b"data: [DONE]": continue
            d=json.loads(l[5:]); tm=d.get("timings") or tm; us=d.get("usage") or us
            for c in d.get("choices",[]):
                x=c.get("delta") or {}
                if x.get("content") or x.get("reasoning_content"): st.append(time.time())
    return dict(t0=t0,st=st,tm=tm,us=us)
ps=[prompt(i) for i in range(N)]
t=time.time()
with ThreadPoolExecutor(4) as e: f=list(e.map(lambda p:call(p,1),ps))
fill=time.time()-t; pt=sum(r["us"].get("prompt_tokens",0) for r in f); time.sleep(2); t=time.time()
with ThreadPoolExecutor(N) as e: res=list(e.map(lambda p:call(p,512),ps))
wall=time.time()-t; tok=sum(r["us"].get("completion_tokens",0) for r in res)
a=max(r["st"][0] for r in res); b=min(r["st"][-1] for r in res); per=tok/max(1,sum(len(r["st"]) for r in res))
ov=sum(sum(a<=s<=b for s in r["st"]) for r in res)*per/(b-a) if b>a else None
tt=sorted(r["st"][0]-r["t0"] for r in res)
row=dict(label=L,n=N,ctx_total=pt,ctx_each=pt//N,fill_s=round(fill,1),fill_tps=round(pt/fill),reread=sum(r["tm"].get("prompt_n") or 0 for r in res),wall=round(wall,1),agg_wall=round(tok/wall,1),agg_overlap=ov and round(ov,1),overlap_s=round(b-a,1),ttft=[round(tt[0],2),round(tt[-1],2)],per_stream=[round(r["tm"].get("predicted_per_second") or 0,1) for r in res])
print(json.dumps(row),flush=True); open(OUT,"a").write(json.dumps(row)+"\n")
