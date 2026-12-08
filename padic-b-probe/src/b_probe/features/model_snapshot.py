"""Resolve immutable HF revisions to LOCAL paths, including tokenizer loading.

Transformers 5.3's tokenizer compatibility checks may call Hub model_info even
when AutoTokenizer(local_files_only=True) was requested on a remote model name.
A resolved local snapshot avoids that metadata request on offline clusters.
"""

import re
from pathlib import Path


def resolve_snapshot(config, allow_download=False, weights=False, cache_dir=None):
    from huggingface_hub import snapshot_download
    revision = config['revision']
    if not re.fullmatch('[0-9a-f]{40}',revision):
        raise ValueError('immutable model revision SHA required')
    patterns = ['config.json','tokenizer*','vocab.json','merges.txt','special_tokens_map.json','added_tokens.json']
    if weights:
        patterns += ['*.safetensors','*.safetensors.index.json']
    directory = Path(snapshot_download(repo_id=config['model'],revision=revision,
                        local_files_only=not allow_download,allow_patterns=patterns,cache_dir=cache_dir))
    if directory.name != revision:
        raise ValueError('unexpected model snapshot revision')
    return directory
