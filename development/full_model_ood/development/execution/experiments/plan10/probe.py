"""Separate smoke run. Compare economical replay and the complete legacy diagnostic path."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
from time import monotonic
from pathlib import Path
from .contract import V,read,sha,digest,require
from .replay import init,prepare,simulate,usage
from ...common.partitions import write


def trial(sym,universe,index):
    day=index['days'][0]
    cases,view,log=prepare(sym,day,index['receipts'][day])
    print(sym,'verified inputs',log,flush=True)
    rows=[universe['baseline']]+[g['specs'][0] for g in universe['groups']]
    start=monotonic()
    x,u=simulate(cases[:4],view,rows,check=True)
    log.update(usage(),elapsed=monotonic()-start,count=x.size,identity=digest([x.tolist(),u.tolist()]))
    return sym,log


if __name__=='__main__':
    root=Path(sys.argv[1])
    data=read(root/'verified.json')
    ctx=mp.get_context('spawn')
    with ProcessPoolExecutor(2,mp_context=ctx,initializer=init,initargs=(ctx.Semaphore(2),)) as p:
        for result in as_completed([p.submit(trial,s,pool,data['index'][V][s]) for s,pool in data['pools'].items()]):
            sym,log=result.result()
            print(sym,log,flush=True)
            write(root/(sym+'.json'),dict(log,verified=sha(root/'verified.json'),replay=sha(Path(__file__).with_name('replay.py'))))
