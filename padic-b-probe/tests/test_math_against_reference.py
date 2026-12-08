from fractions import Fraction
from itertools import product
from math import gcd
import random
import numpy as np
import pytest
import torch

from b_probe.math.finite_ring import Ring
from b_probe.math.tree_targets import Tree, tree_to_targets, exhaustive_ceiling
from b_probe.math.expected_distance import all_pairs, hard_decode, soft_prefix_loss
from b_probe_math_oracle import distance, enumerate_moments


@pytest.mark.parametrize('p,L', [(2,2),(2,3),(3,2),(5,2)])
def test_ring_axioms_exhaustive(p, L):
    ring = Ring(p,L)
    matrix = [[ring.distance(a,b) for b in range(ring.q)] for a in range(ring.q)]
    for a,b in product(range(ring.q), repeat=2):
        assert ring.encode(ring.digits(a)) == a
        assert ring.digits(a)[0] == a % p
        assert matrix[a][b] == matrix[b][a] == float(distance(a,b,p,L))
        assert (matrix[a][b] == 0) == (a == b)
        for k in range(L+1):
            assert ((a-b) % p**k == 0) == (ring.digits(a)[:k] == ring.digits(b)[:k])
        for c in range(ring.q):
            assert matrix[a][c] <= max(matrix[a][b],matrix[b][c])
            assert ring.distance((a+c)%ring.q,(b+c)%ring.q) == matrix[a][b]
        for u in range(ring.q):
            if gcd(u,p) == 1:
                assert ring.distance((a*u)%ring.q,(b*u)%ring.q) == matrix[a][b]


@pytest.mark.parametrize('p,L', [(1,2),(4,2),(9,2),(2,0),(2,-1),(True,2),(2,1.5)])
def test_invalid_ring(p,L):
    with pytest.raises(ValueError):
        Ring(p,L)


def test_nonisometric_permutation():
    ring = Ring(2,2)
    assert ring.distance(0,2) != ring.distance(0,1)
    for a in (-1,4,1.5,True):
        with pytest.raises(ValueError):
            ring.digits(a)


@pytest.mark.parametrize('p,L', [(2,2),(3,2),(5,2)])
def test_exact_rational_expected_oracle(p,L):
    # Nonuniform RATIONAL probabilities, two distinct objects.
    pi = [[[Fraction(r+1,sum(range(1,p+1))) for r in range(p)] for _ in range(L)],
          [[Fraction(p-r,sum(range(1,p+1))) for r in range(p)] for _ in range(L)]]
    target = Fraction(3,8)
    Q, mean, second, loss = enumerate_moments(*pi,p,L,target)
    analyticQ = [Fraction(1)]
    for k in range(L):
        analyticQ.append(analyticQ[-1]*sum(pi[0][k][r]*pi[1][k][r] for r in range(p)))
    assert Q == analyticQ
    assert sum(Q[k]-Q[k+1] for k in range(L))+Q[L] == 1
    assert mean == sum(Fraction(1,2)**k*(Q[k]-Q[k+1]) for k in range(L))
    assert second == sum(Fraction(1,2)**(2*k)*(Q[k]-Q[k+1]) for k in range(L))
    assert loss == second-2*target*mean+target**2
    assert loss > (mean-target)**2  # variance MUST NOT disappear
    tensor = torch.tensor([[[[float(v) for v in digits] for digits in code] for code in pi]], dtype=torch.float64)
    result = soft_prefix_loss(tensor, all_pairs([2]), torch.tensor([float(target)],dtype=torch.float64))
    torch.testing.assert_close(result['Q'],torch.tensor([[float(v) for v in Q]],dtype=torch.float64))
    for key,value in [('mean',mean),('second',second),('loss',loss)]:
        assert float(result[key]) == pytest.approx(float(value), abs=1e-14)


@pytest.mark.parametrize('p', [2,3,5])
def test_onehot_hard_soft(p):
    ring = Ring(p,2)
    codes = [0,p,p**2-1,0]
    pi = torch.nn.functional.one_hot(torch.tensor([[ring.digits(a) for a in codes]]),p).double()
    assert hard_decode(pi).tolist() == [codes]
    pairs = all_pairs([4])
    result = soft_prefix_loss(pi,pairs,torch.zeros(len(pairs),dtype=torch.float64))
    expected = torch.tensor([ring.distance(codes[i],codes[j],.5) for _,i,j in pairs.tolist()],dtype=torch.float64)
    torch.testing.assert_close(result['mean'],expected)
    torch.testing.assert_close(result['second'],expected.square())
    assert result['mean'][-1] >= 0


def test_diagonal_rejected_and_masks():
    pi = torch.full((2,4,2,2),.5)
    with pytest.raises(ValueError,match='distinct'):
        soft_prefix_loss(pi,torch.tensor([[0,1,1]]),torch.zeros(1))
    pairs = all_pairs([2,4])
    assert len(pairs) == 7
    result = soft_prefix_loss(pi,pairs,torch.ones(7))
    assert torch.all(result['Q'][:,1:] <= result['Q'][:,:-1])
    assert torch.all(result['Q'][:,0] == 1)


def test_random_tree_embedding_and_star_ceiling():
    for p in (2,3,5):
        for seed in range(5):
            rng = random.Random(seed)
            parents = [-1]
            active = [0]
            for depth in range(3):
                next_active = []
                for node in active:
                    for _ in range(rng.randint(1,p)):
                        parents.append(node)
                        next_active.append(len(parents)-1)
                active = next_active
            tree, ring = Tree(parents), Ring(p,3)
            codes = tree.embed(ring)
            assert len(codes) == len(set(codes))
            np.testing.assert_array_equal([[ring.distance(a,b) for b in codes] for a in codes],tree.leaf_distances(1/p))
    star = Tree([-1,0,0,0])
    assert not star.representability(Ring(2,2))['representable']
    with pytest.raises(ValueError):
        star.embed(Ring(2,2))
    assert star.embed(Ring(3,1)) == [0,1,2]
    ceiling = exhaustive_ceiling(star.leaf_distances(),Ring(2,2))
    assert ceiling['minimum_mse'] == pytest.approx(1/12)
    assert exhaustive_ceiling(star.leaf_distances(),Ring(3,1))['minimum_mse'] == 0
    with pytest.raises(ValueError,match='budget'):
        exhaustive_ceiling(star.leaf_distances(),Ring(5,4))


def test_unary_tail_does_not_consume_capacity():
    # Split at root, long unary tail: max leaf depth 4 but one digit suffices.
    tree = Tree([-1,0,0,2,3,4])
    assert tree.embed(Ring(2,1)) == [0,1]
    tree = Tree([-1,0,1,2,3,3])  # branching at depth 3 needs L>=4
    assert not tree.representability(Ring(2,3))['representable']
    assert tree.representability(Ring(2,4))['representable']


@pytest.mark.parametrize('parents', [[-1,-1],[-1,2,1],[0],[1,0],[-1,7]])
def test_invalid_trees(parents):
    with pytest.raises(ValueError):
        Tree(parents)


def test_dependency_path_not_ultrametric_and_leafification():
    target = tree_to_targets([-1,0,1])
    assert target['graph_path'][0,2] == 2 > max(target['graph_path'][0,1],target['graph_path'][1,2])
    assert target['leafified'].leaves == [3,4,5]
    assert target['lca_depth'][1,2] == 1
    assert target['lca_depth'][2,2] == 3
    assert target['cophenetic'][2,2] == 0
    assert target['cophenetic'][1,2] == .5


def test_independent_random_probabilities_exhaustive():
    rng = np.random.default_rng(42)
    for p,L in ((2,3),(3,2),(5,2)):
        probs = rng.uniform(.1,1,(2,L,p))
        probs /= probs.sum(-1,keepdims=True)
        oracle = enumerate_moments(probs[0],probs[1],p,L,.31)
        result = soft_prefix_loss(torch.tensor(probs)[None],all_pairs([2]),torch.tensor([.31],dtype=torch.float64))
        assert float(result['mean']) == pytest.approx(float(oracle[1]),abs=2e-14)
        assert float(result['second']) == pytest.approx(float(oracle[2]),abs=2e-14)
        assert float(result['loss']) == pytest.approx(float(oracle[3]),abs=2e-14)


@pytest.mark.parametrize('p,L',[(p,L) for p in (2,3,5) for L in (2,3,4)])
def test_p0_grid_digits_onehot_and_large_ring_samples(p,L):
    ring = Ring(p,L)
    for a in range(ring.q):
        assert ring.encode(ring.digits(a)) == a
    rng = random.Random(p*100+L)
    for _ in range(128):
        a,b,c = (rng.randrange(ring.q) for _ in range(3))
        assert ring.distance(a,c) <= max(ring.distance(a,b),ring.distance(b,c))
    codes = [0,p,ring.q-1,0]
    pi = torch.nn.functional.one_hot(torch.tensor([[ring.digits(c) for c in codes]]),p).double()
    pairs = all_pairs([4])
    output = soft_prefix_loss(pi,pairs,torch.zeros(6,dtype=torch.float64))
    torch.testing.assert_close(output['mean'],torch.tensor([ring.distance(codes[i],codes[j],.5) for _,i,j in pairs.tolist()],dtype=torch.float64))


def test_known_representable_teacher_has_zero_expected_and_hard_error():
    tree = Tree([-1,0,0,1,1,2,2])
    ring = Ring(2,2)
    # Manually specified teacher addresses, NOT learned or built by embed().
    codes = [0,2,1,3]
    gold = torch.tensor(tree.leaf_distances(.5),dtype=torch.float64)
    pi = torch.nn.functional.one_hot(torch.tensor([[ring.digits(c) for c in codes]]),2).double()
    pairs = all_pairs([4])
    target = gold[pairs[:,1],pairs[:,2]]
    result = soft_prefix_loss(pi,pairs,target)
    assert result['loss'].item() == 0.
    assert hard_decode(pi).tolist() == [codes]
    torch.testing.assert_close(result['mean'],target,rtol=0,atol=0)


def test_probability_api_rejects_nonprime_arity():
    pi = torch.full((1,2,2,4),.25)
    with pytest.raises(ValueError,match='prime'):
        soft_prefix_loss(pi,all_pairs([2]),torch.zeros(1))
    with pytest.raises(ValueError,match='prime'):
        hard_decode(pi)
