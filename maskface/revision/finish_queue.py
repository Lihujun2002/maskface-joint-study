"""Finish the user's reduced final budget, then seal and evaluate all 15 models."""
from __future__ import annotations

import os
import subprocess
import sys

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT
from .final_protocol import now, read

CONFIG = ROOT / 'configs/a07_final_speed.json'
FOLDER = OUTPUT / 'small_development'


def run():
    cfg = read(CONFIG)
    lock = FOLDER / 'finish_queue.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    state = {'pid': os.getpid(), 'started_at': now(), 'completed': [], 'config_sha256': sha256(CONFIG)}

    def status(phase, **details):
        state.update(phase=phase, updated_at=now(), **details)
        json_dump(FOLDER / 'finish_queue_status.json', state)
        print({'phase': phase, **details}, flush=True)

    def execute(command, name):
        with (FOLDER / f'{name}.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            status('running', current=name, child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Final completion step failed: {name}')
        state['completed'].append(name)

    try:
        names = []
        for variant in cfg['variants']:
            name = f'final_fast_{variant}_s42'
            names.append(name)
            command = [sys.executable, '-u', '-X', 'utf8', '-m', 'maskface.revision.fast_engine',
                       '--name', name, '--variant', variant, '--initial', cfg['initial'], '--seed', '42']
            for key in ['epochs', 'epoch_samples', 'backbone_lr', 'head_lr', 'attribute_weight',
                        'batch_size', 'microbatch', 'threads', 'final_lr_ratio']:
                command.extend(['--' + key.replace('_', '-'), str(cfg[key])])
            if 'R' in variant:
                command.extend(['--restoration-initial', cfg['restoration_initial']])
            execute(command, name)
        for seed in cfg['seeds']:
            execute([sys.executable, '-X', 'utf8', '-m', 'maskface.revision.input_audit', '--seed', str(seed),
                     '--epochs', str(cfg['epochs']), '--limit', str(cfg['epoch_samples'])], f'final_input_audit_s{seed}')
        if not (OUTPUT / 'final/design.json').exists():
            execute([sys.executable, '-X', 'utf8', '-m', 'maskface.revision.final_protocol', 'register', *names,
                     '--closure-reason', 'The user requests accelerated completion after multiple development trials. Fix the reduced common budget and pretrained auxiliary restorer, retain all unmet numerical targets, complete the three prescribed seeds, and report independent results without further tuning.'],
                    'final_registration')
        execute([sys.executable, '-u', '-X', 'utf8', '-m', 'maskface.revision.formal_queue'], 'formal_completion')
        status('formal_results_ready_for_document_validation', current=None, child_pid=None)
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    run()
