import struct, sys, json, urllib.request, collections
BASE="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/b068eeccbecff93347583944ec4d42bca763b8ce/"
TN={0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16",34:"TQ1_0",35:"TQ2_0",39:"MXFP4"}
class R:
    def __init__(s,url): s.url=url; s.buf=b""; s.pos=0
    def need(s,n):
        while len(s.buf)<s.pos+n:
            start=len(s.buf); req=urllib.request.Request(s.url,headers={"Range":f"bytes={start}-{start+(8<<20)-1}"})
            s.buf+=urllib.request.urlopen(req).read()
    def r(s,fmt):
        n=struct.calcsize(fmt); s.need(n); v=struct.unpack_from("<"+fmt,s.buf,s.pos); s.pos+=n; return v[0] if len(v)==1 else v
    def str(s):
        n=s.r("Q"); s.need(n); v=s.buf[s.pos:s.pos+n].decode("utf-8","replace"); s.pos+=n; return v
def val(f,t):
    sc={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    if t in sc: return f.r(sc[t])
    if t==8: return f.str()
    if t==9:
        et=f.r("I"); n=f.r("Q")
        out=[val(f,et) for _ in range(n)]
        return out if n<=16 else f"<array {n}>"
def read(path):
    f=R(BASE+path); assert f.r("I")==0x46554747; ver=f.r("I"); nt=f.r("Q"); nk=f.r("Q")
    kv={}
    for _ in range(nk):
        k=f.str(); t=f.r("I"); kv[k]=val(f,t)
    ts=[]
    for _ in range(nt):
        n=f.str(); nd=f.r("I"); dims=[f.r("Q") for _ in range(nd)]; t=f.r("I"); off=f.r("Q"); ts.append((n,dims,TN.get(t,str(t))))
    return kv,ts
if __name__=="__main__":
    kv,ts=read(sys.argv[1])
    out={"kv":{k:v for k,v in kv.items() if not k.startswith("tokenizer.ggml.") or not isinstance(v,str) or len(v)<200},"tensors":ts}
    json.dump(out,open(sys.argv[2],"w"),indent=0,default=str)
    print(len(ts),"tensors")
