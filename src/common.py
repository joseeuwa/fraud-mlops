from pathlib import Path
import json
FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
