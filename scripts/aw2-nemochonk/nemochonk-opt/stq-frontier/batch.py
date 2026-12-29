from frontier import *
import traceback

def repack(tag,n):
    if not Path(tag+".ninfer").exists():
        run([Path.home()/"ninfer-lab/oqvenv-cu/bin/python","-u","mix.py",f"{tag}:{n}"],check=True)

def test(tag,n,engram,one):
    repack(tag,n)
    if one: os.environ["NINFER_NANO_ONE_BANK"]="1"
    else: os.environ.pop("NINFER_NANO_ONE_BANK",None)
    label=tag+("_g" if engram else "_plain")
    artifact=work/f"{tag}.ninfer"
    cfg=manifest if engram else None
    steps=[]
    if not Path(label+"_eval65.json").exists(): steps.append("eval")
    if not Path(label+"_own.json").exists(): steps.append("sim")
    print("Measuring",label,"one bank",one,steps)
    measure(label,artifact,cfg,*steps)
    print("Done",label)

if __name__=="__main__":
    for opt in sys.argv[1:]:
        tag,n,engram,one=opt.split(":")
        try: test(tag,int(n),bool(int(engram)),bool(int(one)))
        except Exception:
            traceback.print_exc()
            print("Failed",tag)
