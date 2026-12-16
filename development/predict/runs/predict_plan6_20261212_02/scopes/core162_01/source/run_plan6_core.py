"""Run the separately approved core registry with frozen scientific workers."""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    args=parser.parse_args()
    run,scope=args.run.resolve(),args.scope.resolve()
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    from plan6_retention import read,sha
    old,strict,context=initialize(run)
    for name,expected in read(scope/'source_manifest.json').items():
        if sha(scope/'source'/name)!=expected:raise ValueError('Core operational source changed')
    spec=importlib.util.spec_from_file_location('development.predict.core_operational_runner',scope/'source/run_plan6.py')
    runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)
    runner.verify_partition=old.verify_partition
    runner.resource_observations=old.resource_observations
    runner.schedule(run,core_scope=scope)


if __name__=='__main__':main()
