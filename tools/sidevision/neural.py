"""Local neural development entry point. It cannot enable vehicle control."""
import argparse
import json
from pathlib import Path


def main():
    from .runtime import configure_runtime
    configure_runtime()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('build', 'train', 'export'):
        cmd = sub.add_parser(name)
        cmd.add_argument('config', type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text(encoding='utf-8-sig'))
    if a.command == 'build':
        from .neural_data import build
        result = build(config, config['output'])
        print(json.dumps({'state': result['state'], 'segments': len(result['segments'])}))
    elif a.command == 'train':
        from .neural_train import train
        result = train(config)
        print(json.dumps({k: result[k] for k in ('validation_passed', 'candidate', 'baseline') if k in result}))
    else:
        from .neural_train import export
        print(export(config))


if __name__ == '__main__':
    main()
