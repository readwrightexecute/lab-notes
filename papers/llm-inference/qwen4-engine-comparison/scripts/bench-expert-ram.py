"""Benchmark client for §6 (expert RAM cap): greedy, 500 tokens out, contexts up to ~160K.

Prompt text comes from Basalt's own docs and source, so pass a checkout of the commit under test.

usage: K=<api key> URL=http://127.0.0.1:8080/v1/chat/completions BASALT_SRC=<checkout> python3 bench-expert-ram.py <label> <out.json>
"""
import glob,json,os,random,statistics as st,sys,time,urllib.request as u
URL=os.environ['URL']; K=os.environ['K']; label=sys.argv[1]; out=sys.argv[2]
R=os.environ['BASALT_SRC'].rstrip('/')+'/'
fs=sorted(glob.glob(R+'docs/**/*.md',recursive=True))+sorted(glob.glob(R+'src/**/*.cpp',recursive=True))
random.Random(7).shuffle(fs)
text=''.join('\n=== FILE\n'+open(f,errors='replace').read() for f in fs)
def ask(msgs,n):
    b=json.dumps({'model':'x','messages':msgs,'max_tokens':n,'temperature':0,'stream':True,'stream_options':{'include_usage':True},'chat_template_kwargs':{'enable_thinking':False}}).encode()
    t0=time.perf_counter();f=l=None;us=None;txt=''
    with u.urlopen(u.Request(URL,b,{'Authorization':'Bearer '+K,'Content-Type':'application/json'}),timeout=900) as r:
        for line in r:
            line=line.strip()
            if not line.startswith(b'data: ') or line==b'data: [DONE]': continue
            d=json.loads(line[6:]); us=d.get('usage') or us
            for c in d.get('choices',[]):
                x=c.get('delta',{}).get('content')
                if x: l=time.perf_counter(); f=f or l; txt+=x
    c=(us.get('prompt_tokens_details') or {}).get('cached_tokens',0); g=us['completion_tokens']
    return dict(pt=us['prompt_tokens'],cached=c,gen=g,ttft=round(f-t0,2),pp=round((us['prompt_tokens']-c)/(f-t0)),tg=round((g-1)/max(l-f,1e-6),1)),txt
Q=['Write a complete Python thread-safe LRU cache with TTL and unit tests.','Write an original essay about lighthouses and their keepers.','Explain, in German, how TCP congestion control works.','Prove that the square root of 2 is irrational, then generalise to all primes.']
res=[]
def go(name,msgs,n):
    r,t=ask(msgs,n); r['test']=name; res.append(r); print(label,r,flush=True); return t
ask([{'role':'user','content':'Say hi.'}],8)
for i,q in enumerate(Q*2): go('short',[{'role':'user','content':f'[{random.getrandbits(64):x}] '+q}],500)
for name,chars,reps in (('9K',28000,3),('65K',210000,2),('160K',520000,1)):
    for i in range(reps):
        off=(i*230000)%max(1,len(text)-chars)
        m=[{'role':'user','content':f'[{random.getrandbits(64):x}]\n'+text[off:off+chars]+'\n\nSummarise the most important design decisions above, with specifics.'}]
        t=go(name,m,500)
        m+=[{'role':'assistant','content':t},{'role':'user','content':'Now write a Python test plan for the riskiest one.'}]
        go(name+' follow-up',m,500)
json.dump(res,open(out,'w'))
