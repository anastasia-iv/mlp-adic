from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def load_config(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())
