from pathlib import Path
import subprocess
import sys
import pytest
import yaml
from b_probe.training.config import validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_all_shipped_probe_configs():
    for path in (ROOT/'configs').glob('*.yaml'):
        config = yaml.safe_load(path.read_text())
        if 'probe' in config:
            validate_config(config)


def test_plan_writes_only_commands_and_no_runs(tmp_path):
    output = tmp_path/'plan'
    result = subprocess.run([sys.executable,str(ROOT/'scripts/run_controls.py'),'--base',str(ROOT/'configs/ud_lca_probe_p2.yaml'),
                             '--output',str(output),'--layers','0','--seeds','0','--mode','controls',
                             '--cache','UNUSED','--math-certificate','UNUSED'],capture_output=True,text=True)
    assert result.returncode == 0,result.stderr
    assert (output/'commands.txt').exists()
    assert not (output/'runs').exists()


@pytest.mark.parametrize('value',[{'unknown':1},{'lr':float('nan')},{'depth_cap':9},{'L':3},
                                {'objective':'hard_ste'},{'representation':'typo'}])
def test_invalid_configs(value):
    with pytest.raises(ValueError):
        validate_config(value)
