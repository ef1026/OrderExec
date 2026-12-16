"""Verify plan6 server deliverables; local synchronization remains a separate gate."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from development.report.export_plan6_figures import (read, verified_inputs,
                                                    verified_diagnostics, verified_latency)
from development.report.render_report6 import checked_export


def verify_sources(run):
    """Hash source bytes and all 96 historical models without evaluating labels."""
    from development.predict.common.plan6_storage import digest
    context = read(run/'context.json')
    root = Path(context['root'])
    shared = root/'development/predict/runs/shared/decoupled_20261205_03'
    original = read(run/'data_manifest.json')
    if digest(shared/'data_manifest.json') != original['source_manifest_sha256']:
        raise ValueError('Historical raw-data manifest changed')
    items = read(shared/'data_manifest.json')['files']
    actual = {str(p.relative_to(root)) for symbol in ('IM','ETF') for p in (root/'data'/symbol).glob('*.parquet')}
    if actual != {item['path'] for item in items} or len(items) != original['files']:
        raise ValueError('Raw source inventory changed')
    total = 0
    for item in items:
        path = root/item['path']
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'Raw source changed: {path}')
        total += item['bytes']
    historical = shared/'models_frozen.json'
    if digest(historical) != read(run/'references/inventory.json')['source_manifest_sha256']:
        raise ValueError('Historical model registry changed')
    models = read(historical)['models']
    if len(models) != 96 or len({m['path'] for m in models}) != 96:
        raise ValueError('Historical model inventory must retain all 96 models')
    artifacts = {}
    for model in models:
        folder = root/model['path']
        if digest(folder/'complete.json') != model['complete_sha256']:
            raise ValueError('Historical model manifest changed')
        if digest(folder/'calibration_edges.json') != model['calibration_edges_sha256']:
            raise ValueError('Historical calibration changed')
        for name, expected in read(folder/'complete.json')['files_sha256'].items():
            if digest(folder/name) != expected:
                raise ValueError(f'Historical model artifact changed: {folder/name}')
            artifacts[str(folder/name)] = expected
    return {'raw_file_count':len(items),'raw_bytes_rehashed':total,'historical_models_verified':len(models),
        'historical_artifacts_verified':len(artifacts),'data_manifest_sha256':digest(shared/'data_manifest.json'),
        'historical_model_manifest_sha256':digest(historical),'operation':'Byte hashes only; no label construction or model inference.'}


def verify_csv(path, source):
    """Check every exported value, including undefined cells, against source JSON."""
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(source[0]):
            raise ValueError('Report CSV columns differ from frozen comparison')
        rows = list(reader)
    expected = [{k: '' if v is None else str(v) for k,v in row.items()} for row in source]
    if rows != expected:
        raise ValueError('Report CSV values or row coverage differ from frozen comparison')
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','diagnostics','figures','development-inventory','final-inventory','acceptance','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    _, ancillary, comparison_hash = verified_inputs(run)
    from development.predict.run_plan6 import verify_environment
    from development.predict.common.plan6_storage import digest, json_new, verify_partition
    from development.predict.common.plan6_final import final_entries
    context = read(run/'context.json')
    verify_environment(run/'environment.json')
    if context['prediction_storage'] != 'memory':
        raise ValueError('This run must use the authorized memory prediction policy')
    report = ROOT/'development/report/report6.md'
    tables = report.parent/f'report6_{run.name}_tables'
    receipt = checked_export(tables)
    if (receipt['report_sha256'] != digest(report) or
            receipt['renderer_sha256'] != digest(ROOT/'development/report/render_report6.py') or
            receipt['comparison_sha256'] != comparison_hash):
        raise ValueError('Report or its comparison provenance changed')
    for name in ('diagnostics','figures','development_inventory','final_inventory','acceptance'):
        folder = getattr(args,name)
        key = {'diagnostics':'diagnostics_sha256','figures':'figures_sha256',
               'development_inventory':'development_inventory_sha256',
               'final_inventory':'final_inventory_sha256','acceptance':'acceptance_sha256'}[name]
        if digest(folder/'complete.json') != receipt[key]:
            raise ValueError(f'Report source receipt changed: {name}')
        if name != 'figures':
            checked_export(folder)
        else:
            for item in read(folder/'complete.json')['figures']:
                for filename,spec in item['files'].items():
                    if (folder/filename).stat().st_size != spec['bytes'] or digest(folder/filename) != spec['sha256']:
                        raise ValueError('Figure bytes changed')
    if digest(run/'metrics/legacy_comparison/complete.json') != receipt['legacy_comparison_sha256']:
        raise ValueError('Historical comparison changed')
    verify_partition(run/'metrics/legacy_comparison')
    _, latency_hash = verified_latency(run,ancillary)
    if latency_hash != receipt['latency_sha256']:
        raise ValueError('Latency receipt changed')
    _, _, diagnostic_hash = verified_diagnostics(run,args.diagnostics,ancillary)
    if diagnostic_hash != receipt['diagnostics_sha256']:
        raise ValueError('Diagnostic provenance changed')
    comparison = run/'metrics/final_comparison'
    comp = comparison/verify_partition(comparison)['attempt']
    csv_rows = {name: verify_csv(tables/f'{name}.csv',read(comp/f'{name}.json'))
                for name in ('horizon_comparisons','score_comparisons')}
    tasks = read(run/'registry.json')+[e['task'] for e in final_entries(run)]
    if {p.stem for p in (run/'completed').glob('*.json')} != {t['task_id'] for t in tasks}:
        raise ValueError('Completed receipts contain missing or unregistered tasks')
    predictions = 0
    for task in tasks:
        for path in (run/'predictions'/task['task_id']).rglob('complete.json'):
            meta = read(path)
            if (meta['prediction_storage'] != 'memory' or meta['identity']['prediction_storage'] != 'memory'
                    or set(meta['files']) != {'statistics.json'} or not meta['output_hashes']):
                raise ValueError('A formal prediction partition violates memory retention')
            predictions += 1
        if next((run/'predictions'/task['task_id']).rglob('*.npz'),None) is not None:
            raise ValueError('Unexpected persisted prediction arrays')
    source_protection = verify_sources(run)
    output = args.output.resolve()
    if shutil.disk_usage(output.parent).free < 10*1024**3 + 16*1024**2:
        raise OSError('Audit output lacks space above the 10 GiB floor')
    output.mkdir(parents=True,exist_ok=False)
    json_new(output/'complete.json',{'server_artifact_audit_passed':True,'development_groups':4299,'final_groups':134,
        'csv_rows_verified':csv_rows,'prediction_partitions_checked':predictions,'prediction_arrays_persisted':False,
        'source_protection':source_protection,'frozen_code_hash':context['code_hash'],
        'report_sha256':digest(report),'report_tables_receipt_sha256':digest(tables/'complete.json'),
        'auditor_sha256':digest(__file__),'all_experiments_complete':False,
        'remaining_delivery_checks':['Inspect actual report conclusions and rendered figures against all plan6 requirements.',
                                     'Verify complete local copies of required reports, figures, tables, metadata and audit receipts.'],
        'interface_latency_interpretation':'Measured implementation costs only; no production latency SLA or execution benefit is inferred.'})


if __name__=='__main__':
    main()
