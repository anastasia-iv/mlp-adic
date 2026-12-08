"""Basic integer-ID UD trees; ambiguous multiword-token sentences are excluded."""

from collections import Counter
import hashlib
from pathlib import Path

from b_probe.math.tree_targets import Tree


def word_spans(text, forms):
    cursor, spans = 0, []
    for form in forms:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(form, cursor):
            raise ValueError('word form does not match exact text (no Unicode normalization)')
        spans.append((cursor, cursor+len(form)))
        cursor += len(form)
    if text[cursor:].strip():
        raise ValueError('unmatched trailing text')
    return spans


def parse_conllu(path, split):
    records, exclusions = [], Counter()
    document = None
    blocks = Path(path).read_text().strip().split('\n\n')
    for block in blocks:
        comments, tokens, multiword = {}, [], False
        for line in block.splitlines():
            if line.startswith('#'):
                key, sep, value = line[1:].strip().partition(' = ')
                comments[key] = value if sep else ''
                if key == 'newdoc id':
                    document = value
            elif line.strip():
                fields = line.split('\t')
                if len(fields) != 10:
                    raise ValueError('CoNLL-U requires 10 columns')
                if '-' in fields[0]:
                    multiword = True
                elif '.' not in fields[0]:
                    tokens.append(fields)
        if not tokens:
            continue
        if multiword:
            exclusions['multiword_token_sentence'] += 1
            continue
        if document is None or 'sent_id' not in comments:
            raise ValueError('explicit document ID and sentence ID required')
        if [int(t[0]) for t in tokens] != list(range(1, len(tokens)+1)):
            raise ValueError('nonconsecutive integer token IDs')
        forms = [t[1] for t in tokens]
        text = comments.get('text')
        if text is None:
            text = ''.join(t[1] + ('' if 'SpaceAfter=No' in t[9].split('|') else ' ') for t in tokens).rstrip()
        try:
            spans = word_spans(text, forms)
            parents = [int(t[6])-1 for t in tokens]
            Tree(parents)
        except ValueError as exc:
            exclusions[f'invalid_alignment_or_tree:{exc}'] += 1
            continue
        records.append({'id': comments['sent_id'], 'document': document, 'split': split,
                        'text': text, 'text_hash': hashlib.sha256(text.encode()).hexdigest(),
                        'forms': forms, 'lemmas': [t[2] for t in tokens], 'upos': [t[3] for t in tokens],
                        'parents': parents, 'spans': spans})
    return records, dict(exclusions)
