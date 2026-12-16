"""Finalize plan5 only after replay, statistics, independent audit and visual QA."""
import argparse,re,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from development.execution.local_run import guard,check_lock,read,SOURCE
from development.execution.experiment import sha,dump,verify_partition

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id;m=guard(out);check_lock(out,m)
    replay=read(out/'replay_complete.json');audit=read(out/'independent_audit.json')
    assert replay['combinations']==16208 and replay['partitions']==345 and replay['training_runs']==0
    parents=sum(read(ROOT/SOURCE/'daily'/s/j[2]/j[3]/'complete.json')['parents'] for s,js in m['jobs'].items() for j in js)
    assert replay['independent_simulations']==parents*3942*2==250238160
    assert replay['referenced_parent_rows']==parents*110*2==6982800
    assert replay['logical_parent_rows']==parents*4052*2==257220960
    assert audit['all_checks_passed'] and audit['counts']['simulations']==replay['independent_simulations']
    assert audit['counts']['referenced_rows']==replay['referenced_parent_rows']
    assert len(read(out/'selection.json')['candidates'])==10
    assert verify_partition(out/'analysis',m['identity'])
    report=ROOT/'development/report/report5.md';d=read(out/'report_delivery.json')
    assert sha(report)==d['report_sha256']
    for n,h in d['figures'].items():assert sha(report.parent/'figures'/n)==h,n
    for n,h in d['files'].items():assert sha(out/'analysis'/n)==h,n
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):assert (report.parent/link).exists(),link
    qa=read(out/'visual_qa.json');assert qa['passed'] and qa['report_sha256']==sha(report)
    for n,h in qa['inspected_figures'].items():assert d['figures'][n]==h
    assert sha(ROOT/'development/report/analyze_report5.py')==read(out/'statistics_definition.json')['script_sha256']
    assert sha(ROOT/'development/report/audit_report5.py')==audit['audit_script_sha256']
    assert sha(ROOT/'development/report/render_report5.py')==d['script_sha256']
    source=out/'postprocessing_source';source.mkdir(exist_ok=True);scripts={}
    for n in ('analyze_report5.py','audit_report5.py','render_report5.py','finalize_report5.py'):
        path=ROOT/'development/report'/n;shutil.copy2(path,source/n);scripts[n]=sha(path)
    names=['manifest.json','registry.json','p0.json','p1.json','p2.json','selection.json','selection.lock.json','selection_grid.csv',
      'replay_complete.json','statistics_definition.json','analysis/complete.json','independent_audit.json','report_delivery.json',
      'visual_qa.json','tests.log','source_prediction_reproduction.json']
    dump(out/'complete.json',dict(identity=m['identity'],status='complete',phases='P0-P5 passed',strategies=4052,
        combinations=16208,partitions=345,independent_simulations=replay['independent_simulations'],
        referenced_parent_rows=replay['referenced_parent_rows'],sample_replays=replay['sample_replays'],
        frozen_models=8,training_runs=0,old_results_unchanged=True,report='development/report/report5.md',
        report_sha256=sha(report),figures=len(d['figures']),files={n:sha(out/n) for n in names},postprocessing_source=scripts))
    print('COMPLETE: plan5 replay, statistics, audit and report5 delivered.',flush=True)

if __name__=='__main__':main()
