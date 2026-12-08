import numpy as np
import pytest
from b_probe.data.ud_conllu import word_spans, parse_conllu
from b_probe.data.word_alignment import align_words
from b_probe.data.splits import isolate_splits, assert_disjoint
from b_probe.data.controls import TypeControl, transform_features, control_targets
from b_probe.features.train_only_normalizer import TrainNormalizer


@pytest.mark.parametrize('text,forms', [('Hi,world!', ['Hi',',','world','!']),
                                    ("can't re-enter café—猫", ['ca',"n't",'re','-','enter','café','—','猫'])])
def test_alignment_unicode_and_punctuation(text,forms):
    spans = word_spans(text,forms)
    offsets = [(0,0)]+[(i,i+1) for i in range(len(text))]+[(0,0)]
    groups = align_words(text,spans,offsets,[1]*len(offsets))
    assert len(groups) == len(forms)
    assert groups[-1][-1] <= len(text)
    assert align_words(text,spans,offsets+[(0,0)]*5,[1]*len(offsets)+[0]*5) == groups


def test_alignment_rejects_truncation_and_crossword():
    with pytest.raises(ValueError,match='coverage'):
        align_words('abc',[(0,3)],[(0,2)],[1])
    with pytest.raises(ValueError,match='more than one'):
        align_words('ab cd',[(0,2),(3,5)],[(0,5)],[1])
    with pytest.raises(ValueError):
        word_spans('extra word',['word'])


def test_conllu_mwt_empty_nodes_and_spaceafter(tmp_path):
    path = tmp_path/'sample.conllu'
    path.write_text('# newdoc id = doc1\n# sent_id = sent1\n# text = Hi!\n'
                    '1\tHi\thi\tINTJ\t_\t_\t0\troot\t_\tSpaceAfter=No\n'
                    '1.1\tghost\t_\t_\t_\t_\t_\t_\t_\t_\n'
                    '2\t!\t!\tPUNCT\t_\t_\t1\tpunct\t_\t_\n\n'
                    '# sent_id = sent2\n1-2\tcan\'t\t_\t_\t_\t_\t_\t_\t_\t_\n'
                    '1\tca\tcan\tAUX\t_\t_\t0\troot\t_\t_\n'
                    '2\tn\'t\tnot\tPART\t_\t_\t1\tadvmod\t_\t_\n')
    rows, skipped = parse_conllu(path,'train')
    assert len(rows) == 1 and rows[0]['parents'] == [-1,0]
    assert rows[0]['spans'] == [(0,2),(2,3)]
    assert skipped == {'multiword_token_sentence': 1}


def test_no_split_leakage_and_source_order():
    rows = [{'id':f'{split}{i}', 'document':f'doc{i}' if i==0 else f'{split}{i}',
             'text_hash':f'{split}{i}', 'split':split} for split in ('train','validation','test') for i in range(20)]
    result, removed = isolate_splits(rows)
    assert len(removed) == 2
    assert_disjoint(result)
    reverse, _ = isolate_splits(list(reversed(rows)))
    assert {r['id']:r['split'] for r in result} == {r['id']:r['split'] for r in reverse}
    with pytest.raises(ValueError,match='leakage'):
        assert_disjoint([rows[0],rows[20]])
    duplicates = [{'id':'a','document':'d1','text_hash':'same','split':'train'},
                  {'id':'b','document':'d2','text_hash':'same','split':'train'}]
    assert isolate_splits(duplicates)[0] == isolate_splits(list(reversed(duplicates)))[0]


def test_train_normalizer_and_controls():
    normalizer = TrainNormalizer().fit([(np.array([[1.,2.],[3.,4.]]),'train')])
    state = normalizer.state()
    assert normalizer.transform([[100.,200.]]).max() > 100
    assert normalizer.state() == state
    with pytest.raises(ValueError):
        TrainNormalizer().fit([(np.ones((2,2)),'test')])
    with pytest.raises(ValueError):
        normalizer.fit([(np.ones((2,2)),'train')])
    records = [{'forms':['A','b','A']}]
    control = TypeControl(records,2,3,17)
    assert control.labels(['A','a'])[0] == control.labels(['A','a'])[1]
    assert control.labels(['unseen','new']) == [0,0]
    row = {'id':'s1','forms':['A','b','a']}
    x = np.arange(12).reshape(3,4)
    np.testing.assert_array_equal(transform_features(x,row,'random',7,control),transform_features(x,row,'random',7,control))
    target = control_targets(np.ones((3,3)),row,'word_type',7,control,.5)
    assert target[0,2] == 0
    assert np.unique(transform_features(x,row,'length',7,control)).size == 1
