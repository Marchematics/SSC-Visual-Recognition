"""Remote-only public entry point; keep the executed archival sources unchanged.

This adapter changes the historical partition-boundary deadline and final
completion flag only. Use the scheduler's hard wall-time limit as well.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

FILES = {'locked': 'ssc_review_locked_confirmation_20261127.py',
         'full-opq': 'ssc_review_locked_full_opq_20261127.py'}


def adapt_source(source):
    tree = ast.parse(source)
    guards = completion = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and ast.unparse(node.test.left) == 'time.time()'
                and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value in (1795734780, 1795735020)):
            node.test.comparators[0] = ast.Name(id='PUBLIC_DEADLINE_UNIX', ctx=ast.Load())
            guards += 1
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and ast.unparse(node.targets[0]) == "r['complete']"
                and isinstance(node.value, ast.Constant) and node.value.value is True):
            node.value = ast.parse("len(r['partitions']) == 3", mode='eval').body
            completion += 1
    if (guards, completion) != (1, 1):
        raise ValueError('Unexpected archival program; expected one deadline and completion assignment')
    return ast.fix_missing_locations(tree)


def complete_matrix(record):
    expected = set(record['plan']['methods'])
    return (sorted(record['partitions']) == [0, 1, 2]
            and len(record['rows']) == 3 * len(expected)
            and all({v['method'] for v in record['rows'] if v['split'] == i} == expected
                    for i in range(3)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=FILES, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deadline-utc', required=True, help='Newly authorized timezone-aware ISO8601 end time')
    a = p.parse_args()
    try:
        deadline = datetime.fromisoformat(a.deadline_utc.replace('Z', '+00:00'))
        if deadline.tzinfo is None or deadline.timestamp() <= time.time():
            raise ValueError('Deadline must be timezone-aware and in the future')
        if not a.data.is_dir() or a.output.exists():
            raise ValueError('Input directory must exist and output must be new')
    except ValueError as error:
        p.error(str(error))
    directory = Path(__file__).resolve().parent
    original = directory / FILES[a.experiment]
    source = original.read_bytes()
    manifest = json.loads((directory.parent / 'confirmation_source_manifest.json').read_text())
    expected = next(v['sha256'] for v in manifest['files'] if v['file'] == original.name)
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError('Archival scientific source changed')
    tree = adapt_source(source.decode())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    marker = a.output.with_name(a.output.name + '.entrypoint.json')
    provenance = {'original_source_sha256': expected,
                  'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'executed_ast_sha256': hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
                  'deadline_utc': deadline.astimezone(timezone.utc).isoformat(),
                  'changes': ['partition-boundary deadline', 'complete only after three partitions'],
                  'hard_stop': 'Required external scheduler/job wall-time limit', 'complete': False}
    with marker.open('x') as f:
        json.dump(provenance, f, indent=2)
    sys.path.insert(0, str(directory))
    namespace = {'__name__': 'ssc_public_confirmation', '__file__': str(original),
                 'PUBLIC_DEADLINE_UNIX': deadline.timestamp()}
    try:
        exec(compile(tree, str(original), 'exec'), namespace)
        namespace['run'](SimpleNamespace(data=a.data, output=a.output))
        result_path = a.output / 'result.json'
        result = json.loads(result_path.read_text())
        result['complete'] = complete_matrix(result)
        provenance['complete'] = result['complete']
        result['public_entrypoint'] = provenance
        result_path.write_text(json.dumps(result, indent=2) + '\n')
        if not result['complete']:
            raise RuntimeError('Incomplete partition matrix; partial records retained, complete=False')
    finally:
        marker.write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
