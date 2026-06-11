import glob, json, os, sys
sys.path.insert(0, os.environ["CLONE"])
from kernelgym.toolkit.kernelbench.validate_triton_impl import fillKernelExecResult

class R:
    def __init__(self): self.decoy_kernel=False; self.metadata={}

def winning_code(t):
    br=(t.get("best") or {}).get("round")
    rs=t.get("rounds") or []
    return next((r for r in rs if r.get("round")==br), rs[-1] if rs else {}).get("kernel_code","")

def main():
    here=os.path.dirname(os.path.abspath(__file__))
    exp=os.path.dirname(here)   # distill/ (results/ lives at top after 2026-06-10 restructure)
    rows=[]
    for f in sorted(glob.glob(os.path.join(exp,"results/all100/transcripts/*.json"))):
        t=json.load(open(f)); src=winning_code(t)
        r=R()
        try: fillKernelExecResult(r, src)
        except Exception: r.decoy_kernel=True
        rows.append({"name":t["name"], "compliant": not r.decoy_kernel})
    compliant=sum(x["compliant"] for x in rows)
    json.dump({"total":len(rows),"compliant":compliant,
               "noncompliant":[x["name"] for x in rows if not x["compliant"]]},
              open(os.path.join(exp,"results/all100/ast_regrade.json"),"w"), indent=2)
    print(json.dumps({"total":len(rows),"compliant":compliant}))

if __name__=="__main__": main()
