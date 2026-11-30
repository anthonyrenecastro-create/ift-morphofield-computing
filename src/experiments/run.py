import argparse,json
from dataclasses import replace
from pathlib import Path
from src.computing.runtime import Config,run

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,default=12); p.add_argument('--steps',type=int,default=150); p.add_argument('--seed',type=int,default=11); p.add_argument('--gamma',type=float,default=.5); p.add_argument('--mode',choices=['fixed','adaptive','paired'],default='paired'); p.add_argument('--output',default='results/run.json'); a=p.parse_args(); c=Config(n=a.n,steps=a.steps,seed=a.seed,gamma=a.gamma,mode='fixed' if a.mode=='paired' else a.mode); result=run(c) if a.mode!='paired' else {m:run(replace(c,mode=m)) for m in ('fixed','adaptive')}; out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,allow_nan=False,indent=2)); print(out)
if __name__=='__main__': main()
