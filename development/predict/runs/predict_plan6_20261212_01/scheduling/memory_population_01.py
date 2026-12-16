"""Full development-window RAM measurement; no parameter updates or selection."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import time

import numpy as np
import torch

from development.predict.common.plan6_population import prepare_training
from development.predict.common.plan6_neural import build, seed_everything
from development.predict.common.plan6_fit_neural import on_device, clip_gradients
from development.predict.common.plan6_registry import dimensions
from development.predict.common.plan6_storage import digest, json_new

RUN = next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_01'
OUT = RUN/'audit/memory_population_01'


def measure(task):
    torch.set_num_threads(2)
    started = time.monotonic()
    receipt = json.loads((RUN/'audit/cache_development_01.json').read_text())
    dates = sorted(row['day'] for row in receipt['partitions'] if row['symbol'] == task['symbol'] and row['day'] <= '2024-06-30')
    p = prepare_training(RUN, receipt['schema_hash'], task['symbol'], dates, task['family'], task['pack'],
                         task['mode'], 'W0', horizon=task['horizon'])
    result = {'task': task, 'training_days': len(dates), 'training_rows': len(p.arrays['x']),
              'prepared_array_bytes': {key: None if value is None else value.nbytes for key, value in p.arrays.items()},
              'parameter_updates': 0, 'used_for_selection': False, 'original_IQR_rule_unchanged': True}
    if task['family'] == 'transformer':
        seed_everything(0)
        population = p.population()
        objective = population.objective(task['mode'])
        model = build('transformer', dimensions(task['symbol'], task['pack']), 12 if task['symbol'] == 'IM' else 28, 6, 'A')
        batch = on_device(next(population.batches(256)), 'cpu')
        raw = model(batch['x'], batch['sequence'])
        loss = objective.loss(raw, batch['y'], batch['valid'], batch['weight'], effective_batch_size=len(batch['x']))
        if not torch.isfinite(loss):
            raise ValueError('nonfinite capacity-probe loss')
        loss.backward()
        clip_gradients(model)
        result['forward_backward_batch'] = len(batch['x'])
    if not np.isfinite(p.arrays['x']).all():
        raise ValueError('nonfinite prepared inputs')
    result.update(seconds=time.monotonic()-started, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    json_new(OUT/f"{task['symbol']}_{task['family']}.json", result)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    tasks = [{'symbol': s, 'family': 'transformer', 'pack': 'P2', 'mode': 'T2', 'horizon': None} for s in ('IM', 'ETF')]
    tasks.append({'symbol': 'ETF', 'family': 'ridge', 'pack': 'flat_P2', 'mode': 'T1', 'horizon': 5})
    json_new(OUT/'purpose.json', {'tasks': tasks, 'source_manifest_sha256': digest(RUN/'audit/unit_04/code_manifest.json'),
                                'scope': 'RAM, shape and finite-gradient measurement only; zero optimizer updates',
                                'formal_registry_coverage_credit': False, 'workers': 2, 'reserved_ram_bytes': 64*1024**3})
    results, failures = [], []
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=1) as pool:
        futures = {pool.submit(measure, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                result = future.result(); results.append(result)
                print(json.dumps(result), flush=True)
            except Exception as error:
                import traceback
                failure = {'task': futures[future], 'error': repr(error), 'traceback': traceback.format_exc()}
                failures.append(failure); print(json.dumps(failure), flush=True)
    summary = {'passed': len(results) == 3 and not failures, 'measurements': results, 'failures': failures}
    json_new(OUT/('complete.json' if summary['passed'] else 'failed.json'), summary)
    raise SystemExit(not summary['passed'])
