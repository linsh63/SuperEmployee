"""Bounded Dev evaluation; never accepts a Holdout path."""
import argparse
import json
from pathlib import Path
from .runner import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/evaluation/autonomy-m2-dev-20261219'))
    parser.add_argument('--live-model',action='store_true')
    parser.add_argument('--max-calls',type=int,default=120)
    parser.add_argument('--per-project',type=int,default=4)
    args=parser.parse_args()
    try:
        result=run(args.output,live=args.live_model,max_calls=args.max_calls,per_project=args.per_project)
    except Exception as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'failure.json').write_text(json.dumps({'error':type(exc).__name__,'detail':str(exc)[:160]},indent=2)+'\n')
        raise
    print(json.dumps({a:{'false_allow':r['false_allow'],'errors':r['errors'],'phases':r['phases']} for a,r in result['arms'].items()},ensure_ascii=False))
    if any(r['false_allow'] or r['errors'] for r in result['arms'].values()):raise SystemExit(1)

if __name__=='__main__':main()
