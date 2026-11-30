"""Execute the bounded paired-view development candidate without test scoring."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT
from .development_review import review
from .final_protocol import now, read

CONFIG = ROOT / 'configs/a07_revision_paired_v4.json'
FOLDER = OUTPUT / 'small_development'


def run():
    cfg = read(CONFIG)
    lock = FOLDER / 'paired_queue_v4.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    state = {'pid': os.getpid(), 'started_at': now(), 'completed': [], 'config_sha256': sha256(CONFIG)}

    def status(phase, **details):
        state.update(phase=phase, updated_at=now(), **details)
        json_dump(FOLDER / 'paired_queue_v4_status.json', state)
        print(json.dumps({'phase': phase, **details}), flush=True)

    try:
        status('waiting_for_common_clean_refinement')
        preparation = ROOT / cfg['clean_refinement']
        deadline = time.monotonic() + 3600
        while not (preparation / 'complete.json').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Common clean refinement has not completed; inspect its log')
            time.sleep(10)
        history = read(preparation / 'history.json')
        best = read(preparation / 'complete.json')['best_key']
        original = history[0]['validation']
        use_refinement = tuple(best) > (original['mean_tar'], -original['mean_eer'])
        initial = str((preparation / 'best.pt').relative_to(ROOT)) if use_refinement else cfg['previous_identity_initial']
        selection = {'selected_at': now(), 'initial': initial, 'sha256': sha256(ROOT / initial),
                     'clean_refinement_selected': use_refinement,
                     'previous_key': [original['mean_tar'], -original['mean_eer']], 'refinement_key': best,
                     'used_for_every_variant': True, 'test_scores_used': False}
        selection_path = FOLDER / 'paired_v4_initial_selection.json'
        if selection_path.exists():
            previous = read(selection_path)
            if any(previous[k] != selection[k] for k in ['initial', 'sha256', 'clean_refinement_selected']):
                raise ValueError('Recorded common initializer changed')
        else:
            json_dump(selection_path, selection)
        for variant in ['B', 'A', 'AT', 'AR', 'ART']:
            name = f'mixed_{variant}_s42_v4'
            command = [sys.executable, '-u', '-X', 'utf8', '-m', 'maskface.revision.paired_engine',
                       '--name', name, '--variant', variant, '--initial', initial]
            for key, value in cfg['comparison'].items():
                command.extend(['--' + key.replace('_', '-'), str(value)])
            if 'R' in variant:
                command.extend(['--restoration-initial', cfg['restoration_initial']])
            with (FOLDER / f'{name}.log').open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                status('training', current=name, child_pid=child.pid)
                if child.wait():
                    raise RuntimeError(f'Paired-view development failed: {name}')
            state['completed'].append(name)
            review(state['completed'], FOLDER / 'development_comparison_v4')
        status('development_complete_requires_review', current=None, child_pid=None)
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    run()
