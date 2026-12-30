# usage: deep.py URL target_tokens out.jsonl label : one very long prompt with three hidden facts
import json, sys, time, uuid, random, urllib.request
U,n,OUT,L=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; random.seed(11)
words="harbor signal copper meadow lantern quarry violet engine orchard canyon ember ledger falcon granite thicket compass ribbon tundra beacon parcel".split()
w=[random.choice(words)+("." if random.random()<.08 else "") for _ in range(int(n/1.35))]
facts={.1:("Alder","48213"),.5:("Birch","90576"),.9:("Cedar","31748")}
for f in sorted(facts,reverse=True): w.insert(int(len(w)*f),f". The secret code for vault {facts[f][0]} is {facts[f][1]}.")
body={"model":"nano","stream":True,"max_tokens":3000,"temperature":0,"stream_options":{"include_usage":True},"messages":[{"role":"user","content":f"[{uuid.uuid4().hex}] The text below is mostly filler, with three secret vault codes hidden in it.\n\n"+" ".join(w)+"\n\nWhat are the secret codes for vaults Alder, Birch and Cedar? Answer with just the three codes."}]}
t0=time.time(); first=None; txt=""; tm={}; us={}
try:
    with urllib.request.urlopen(urllib.request.Request(U+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1000) as r:
        for line in r:
            line=line.strip()
            if not line.startswith(b"data:") or line==b"data: [DONE]": continue
            d=json.loads(line[5:]); tm=d.get("timings") or tm; us=d.get("usage") or us
            if d.get("error"): print("ERR",d["error"])
            for c in d.get("choices",[]):
                dl=c.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content"): first=first or time.time()
                txt+=dl.get("content") or ""
    row={"label":L,"prompt_tokens":us.get("prompt_tokens"),"ttft_s":round(first-t0,1),"pp":round(tm.get("prompt_per_second") or 0),"tg":round(tm.get("predicted_per_second") or 0,1),"tg_n":tm.get("predicted_n"),"found":[v[1] in txt for v in facts.values()],"answer":txt[-160:]}
except urllib.error.HTTPError as e: row={"label":L,"error":e.read()[:500].decode()}
except Exception as e: row={"label":L,"error":repr(e),"after_s":round(time.time()-t0)}
print("DEEP",json.dumps(row),flush=True); open(OUT,"a").write(json.dumps(row)+"\n")
