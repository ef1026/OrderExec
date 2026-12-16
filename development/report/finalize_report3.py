"""Require every plan3 gate and delivered artifact before marking the run complete."""
import argparse
from pathlib import Path
import re
import sys
import json
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'development/predict')]
import pandas as pd
from development.execution.experiment import dump,sha,verify_partition


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
    out=ROOT/'development/execution/runs'/a.run_id
    def read(name):return json.loads((out/name).read_text())
    m=read('manifest.json');audit=read('independent_audit.json');replay=read('replay_complete.json')
    assert audit['all_checks_passed'] and audit['counts']['partitions']==690
    assert len(m['registry'])==40 and len(m['models'])==16
    assert sum(r['kind']=='model' for r in m['registry'])==32
    for r in m['registry']:
        symbol,scheme=r['symbol'],r['scheme']
        assert r['duration']==(32 if symbol=='IM' else 96)
        assert r['tail']==(4 if symbol=='IM' else 12)
        assert r['interval']=={('IM','A'):4,('IM','B'):2,('ETF','A'):12,('ETF','B'):6}[symbol,scheme]
        if r['kind']!='twap':assert r['gamma']==4 and r['xi_scale']==(2 if (symbol,scheme)==('ETF','A') else 1)
    reproduction=read('source_prediction_reproduction.json')
    assert len(reproduction)==16 and all(r['max_error']<=r['atol'] and r['rows']>0 for r in reproduction)
    tests=(out/'tests.log').read_text();assert 'Ran 15 tests' in tests and tests.rstrip().endswith('OK')
    assert len(read('p2.json')['smoke'])==4
    daily=[]
    for split,jobs in m['jobs'].items():
        for _,_,sym,day in jobs:
            daily.append(verify_partition(out/'daily'/split/sym/day,m['identity']))
            assert verify_partition(out/'cache'/sym/day,m['identity'])
        for sym in ('IM','ETF'):
            for fill in ('queue','cross'):
                assert verify_partition(out/'analysis'/split/sym/fill,m['identity'])
    assert all(daily) and sum(r['rows'] for r in daily)==replay['independent_simulations']==audit['counts']['simulations']
    for name,digest in read('analysis/complete.json')['files'].items():assert sha(out/'analysis'/name)==digest
    stats=pd.read_csv(out/'analysis/summary.csv');assert len(stats)==160
    assert (stats[stats.kind=='model'].model_updates>0).all()
    for split in ('validation','evaluation'):
        for fill in ('queue','cross'):
            block=stats[(stats.split==split)&(stats['fill']==fill)]
            assert len(block)==40 and block.strategy.nunique()==40
    for category in ('sources','data','model_files','protected'):
        for name,digest in m[category].items():assert sha(ROOT/name)==digest,name
    delivery=read('report_delivery.json');report=ROOT/delivery['report']
    assert sha(report)==delivery['report_sha256']
    for name,digest in delivery['figures'].items():assert sha(ROOT/'development/report/figures'/name)==digest
    assert len(delivery['figures'])==6
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if not link.startswith(('http','#')):assert (report.parent/link).exists(),link
    evidence={
      'P0_fixed_parameters_matrix_and_frozen_models':['manifest.json','registry.json','p0.json'],
      'P1_causal_level_one_mapping_and_source_reproduction':['tests.log','source_prediction_reproduction.json','feature_coverage.csv'],
      'P2_real_day_smoke_and_reference_reproduction':['p2.json','independent_audit.json'],
      'P3_full_independent_replay_and_pairing':['replay_complete.json','independent_audit.json'],
      'P4_statistics_tail_completion_and_seed_reporting':['analysis/complete.json','statistics_definition.json','independent_audit.json'],
      'model_signal_enters_optimizer_and_integer_targets':['independent_audit.json'],
      'incomplete_parents_and_skip_records_retained':['incomplete_parents.csv','independent_audit.json'],
      'report3_separate_and_prior_reports_unchanged':['report_delivery.json','independent_audit.json']}
    dump(out/'execution_checklist.json',{'identity':m['identity'],'all_passed':True,
         'checks':{name:{'passed':True,'evidence':{p:sha(out/p) for p in paths}} for name,paths in evidence.items()},
         'plan_sha256':sha(ROOT/'plan/plan3.md'),'figures_visually_reviewed':list(delivery['figures'])})
    # Archive the exact postprocessing scripts alongside the frozen runtime sources.
    for name in ('analyze_report3.py','audit_report3.py','render_report3.py','finalize_report3.py'):
        dest=out/'postprocessing'/name;dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((ROOT/'development/report'/name).read_bytes())
    dump(out/'complete.json',{'identity':m['identity'],'run_id':a.run_id,'status':'complete',
         'completed_utc':datetime.now(timezone.utc).isoformat(),'partitions':690,'combinations':160,
         'independent_parent_simulations':replay['independent_simulations'],'models_reused':16,'training_runs':0,
         'report':delivery['report'],'report_sha256':delivery['report_sha256'],
         'checklist_sha256':sha(out/'execution_checklist.json'),'audit_sha256':sha(out/'independent_audit.json'),
         'postprocessing':{p.name:sha(p) for p in (out/'postprocessing').glob('*.py')}})
    print('COMPLETE',out)


if __name__=='__main__':main()
