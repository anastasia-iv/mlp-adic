def align_words(text, spans, offsets, attention_mask):
    """Offsets are character intervals of a FAST tokenizer on exact source text.

    Leading whitespace is allowed; a piece overlapping two words is rejected.
    Overlapping pieces on a Unicode character are allowed if coverage is complete.
    Special/pad tokens with empty intervals do not represent words.
    """
    if len(offsets) != len(attention_mask):
        raise ValueError('offset/mask length mismatch')
    groups = [[] for _ in spans]
    coverage = [set() for _ in spans]
    for t, ((start, stop), active) in enumerate(zip(offsets, attention_mask)):
        if not active or start == stop:
            continue
        if not 0 <= start < stop <= len(text):
            raise ValueError('invalid tokenizer character offsets')
        overlap = [i for i, (a, b) in enumerate(spans) if max(a, start) < min(b, stop)]
        if len(overlap) > 1:
            raise ValueError('subtoken spans more than one word')
        if not overlap:
            if text[start:stop].strip():
                raise ValueError('unassigned non-whitespace subtoken')
            continue
        i = overlap[0]
        a, b = spans[i]
        if start < a and text[start:a].strip():
            raise ValueError('unassigned prefix in subtoken')
        if stop > b and text[b:stop].strip():
            raise ValueError('unassigned suffix in subtoken')
        groups[i].append(t)
        coverage[i].update(range(max(a, start), min(b, stop)))
    for (a, b), pieces, covered in zip(spans, groups, coverage):
        if not pieces or covered != set(range(a, b)):
            raise ValueError('incomplete word coverage/truncation')
    return groups
