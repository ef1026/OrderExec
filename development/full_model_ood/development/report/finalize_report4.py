"""Commit plan4 delivery only after replay, statistics, audit and visual QA succeed."""
import argparse
from pathlib import Path
import re
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from development.execution.sweep_run import read,guard,check_lock,PRIOR,ORACLE
from development.execution.experiment import dump,sha,verify_partition


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id;m=guard(out);check_lock(out,m)
    replay=read(out/'replay_complete.json');audit=read(out/'independent_audit.json')
    assert replay['independent_simulations']==112176064 and replay['combinations']==7072
    assert replay['training_runs']==0 and audit['all_checks_passed']
    assert audit['reproduced_reference_rows'][PRIOR]==2537920
    assert audit['reproduced_reference_rows'][ORACLE]==6598592
    assert len(read(out/'selection.json')['candidates'])==20
    assert verify_partition(out/'analysis',m['identity'])
    report=ROOT/'development/report/report4.md';delivery=read(out/'report_delivery.json')
    assert sha(report)==delivery['report_sha256']
    for name,h in delivery['figures'].items():assert sha(report.parent/'figures'/name)==h
    for name,h in delivery['files'].items():assert sha(out/'analysis'/name)==h
    assert sha(out/'analysis/plot_values.csv')==delivery['plot_values']
    assert sha(out/'analysis/behavior_equivalence.csv')==delivery['behavior_equivalence']
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if not link.startswith(('http','#')):assert (report.parent/link).exists(),link
    qa=read(out/'visual_qa.json');assert qa['passed'] and qa['report_sha256']==sha(report)
    for name,h in qa['inspected_figures'].items():assert delivery['figures'][name]==h
    assert sha(ROOT/'development/report/analyze_report4.py')==read(out/'statistics_definition.json')['script_sha256']
    assert sha(ROOT/'development/report/audit_report4.py')==audit['audit_script_sha256']
    assert sha(ROOT/'development/report/render_report4.py')==delivery['script_sha256']
    source=out/'postprocessing_source';source.mkdir(exist_ok=True)
    scripts={}
    for name in ('analyze_report4.py','audit_report4.py','render_report4.py','finalize_report4.py'):
        src=ROOT/'development/report'/name;shutil.copy2(src,source/name);scripts[name]=sha(src)
    checkpoints=['manifest.json','registry.json','p0.json','p1.json','p2.json','selection.json','selection.lock.json',
        'selection_grid.csv','replay_complete.json','statistics_definition.json','analysis/complete.json',
        'independent_audit.json','report_delivery.json','visual_qa.json','tests.log','source_prediction_reproduction.json']
    dump(out/'complete.json',dict(identity=m['identity'],status='complete',phases='P0-P5 passed',
        strategies=1768,combinations=7072,partitions=690,independent_simulations=112176064,
        frozen_models=16,training_runs=0,old_results_unchanged=True,
        report='development/report/report4.md',report_sha256=sha(report),figures=len(delivery['figures']),
        files={n:sha(out/n) for n in checkpoints},postprocessing_source=scripts))
    print('COMPLETE: plan4 replay, selection, statistics, audit and report4 delivered.',flush=True)


if __name__=='__main__':main()
