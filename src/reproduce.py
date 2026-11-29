"""Run experiments in a new directory; never overwrite archived evidence."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from run_paths import REPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Combined AWID3 CSV')
    parser.add_argument('--name', required=True, help='Unique run directory name')
    parser.add_argument('--mode', choices=['frozen', 'dynamic'], default='frozen')
    parser.add_argument('--ablation', action='store_true', help='Also run frozen 22-feature ablation')
    args = parser.parse_args()
    if not args.name or args.name in ('.', '..') or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.name):
        parser.error('Use a simple run name: letters, digits, hyphen or underscore')
    if args.ablation and args.mode != 'frozen':
        parser.error('Ablation is paired with the frozen primary configuration')
    if not args.data.is_file():
        parser.error('Input CSV not found')
    root = REPO / 'runs' / args.name
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.data, root / 'AWID3_EvilTwin_RogueAP_WithSource.csv')
    env = dict(os.environ, AWID3_RUN_DIR=str(root), AWID3_SELECTION_MODE=args.mode)
    scripts = sorted((REPO / 'src').glob('0[1-8]_*.py'))
    expected = 8 if args.ablation else 7
    scripts = [p for p in scripts if int(p.name[:2]) <= expected]
    if [int(p.name[:2]) for p in scripts] != list(range(1, expected+1)):
        raise RuntimeError('Missing or duplicate pipeline scripts')
    for script in scripts:
        print('Running', script.name, flush=True)
        subprocess.run([sys.executable, str(script)], cwd=root, env=env, check=True)
    print('Completed:', root)

if __name__ == '__main__':
    main()
