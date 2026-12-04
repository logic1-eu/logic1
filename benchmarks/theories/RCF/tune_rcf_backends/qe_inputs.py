"""Local formula and parameter snapshots for the source QE benchmarks.

Copied from ``logic1/theories/RCF/test_qe.py``; see ``benchmark.md`` for
the source revision and verification record. These definitions do not
import the source test module. Formula construction precedes timing.
"""


import pytest

from logic1.firstorder import All, And, Ex, F, Implies, Or, T
from logic1.theories.RCF import Clustering, VV


a, b, c, d, x, y, z = VV.get('a', 'b', 'c', 'd', 'x', 'y', 'z')

phi_1 = All(x, Ex((y, z), And(y >= 0, z >= 0, y - z == x)))

phi_2 = All(x, Ex((y, z), And(y >= 0, z >= 0, y - z == x, a * x + b == 0)))

phi_3 = All(x, Ex((y, z), And(y >= 0, z >= 0, y + z == x)))

phi_4 = Ex(x, a * x + b == 0)

phi_5 = Ex(x, a * x + b <= 0)

phi_6 = Ex(x, And(a * x + b <= 0, x <= b))

phi_7 = Ex(x, a * x**2 + b * x + c == 0)


ellipse = All(
    (x, y),
    Implies(
        b**2 * (x - c)**2 + a**2 * y**2 - a**2 * b**2 == 0,
        x**2 + y**2 <= 1,
    ),
)

a1, a2, a3, a4, a5 = VV.get('a1', 'a2', 'a3', 'a4', 'a5')

b1, b2, b3, b4, b5 = VV.get('b1', 'b2', 'b3', 'b4', 'b5')

c1, c2, c3, c4, c5 = VV.get('c1', 'c2', 'c3', 'c4', 'c5')

five_generic = Ex(
    x,
    And(
        a1 * x**2 + b1 * x + c1 == 0,
        a2 * x**2 + b2 * x + c2 == 0,
        a3 * x**2 + b3 * x + c3 < 0,
        a4 * x**2 + b4 * x + c4 < 0,
        a5 * x**2 + b5 * x + c5 < 0,
    ),
)

motzkin = All(
    x,
    Implies(And(x >= 0, y >= 0), 1 + x * y * (x + y - 3) >= 0),
)

CLUSTERING_CHOICES = (Clustering.NONE, Clustering.FULL)

BASIC_QE_CASES = [
        pytest.param(phi_1, Clustering.NONE, T, id='phi-1-none'),
        pytest.param(phi_1, Clustering.FULL, T, id='phi-1-full'),
        pytest.param(
            phi_2,
            Clustering.NONE,
            And(b == 0, a == 0),
            id='phi-2-none',
        ),
        pytest.param(
            phi_2,
            Clustering.FULL,
            And(b == 0, a == 0),
            id='phi-2-full',
        ),
        pytest.param(phi_3, Clustering.NONE, F, id='phi-3-none'),
        pytest.param(phi_3, Clustering.FULL, F, id='phi-3-full'),
        pytest.param(
            phi_4,
            Clustering.NONE,
            Or(b == 0, a != 0),
            id='phi-4-none',
        ),
        pytest.param(
            phi_4,
            Clustering.FULL,
            Or(b == 0, a != 0),
            id='phi-4-full',
        ),
        pytest.param(
            phi_5,
            Clustering.NONE,
            Or(b <= 0, a != 0),
            id='phi-5-none',
        ),
        pytest.param(
            phi_5,
            Clustering.FULL,
            Or(b <= 0, a != 0),
            id='phi-5-full',
        ),
        pytest.param(
            phi_6,
            Clustering.NONE,
            Or(a > 0, And(b <= 0, a == 0), And(a < 0, a * b + b <= 0)),
            id='phi-6-none',
        ),
        pytest.param(
            phi_6,
            Clustering.FULL,
            Or(a > 0, And(b <= 0, a == 0),
               And(a < 0, a**2 * b + a * b >= 0)),
            id='phi-6-full',
        ),
        pytest.param(
            phi_7,
            Clustering.NONE,
            Or(
                And(c == 0, b == 0, a == 0),
                And(b < 0, a == 0),
                And(b > 0, a == 0),
                And(a < 0, 4 * a * c - b**2 == 0),
                And(a < 0, 4 * a * c - b**2 < 0),
                And(a > 0, 4 * a * c - b**2 == 0),
                And(a > 0, 4 * a * c - b**2 < 0),
            ),
            id='phi-7-none',
        ),
        pytest.param(
            phi_7,
            Clustering.FULL,
            Or(
                And(c == 0, b == 0, a == 0),
                And(b != 0, a == 0),
                And(a != 0, 4 * a * c - b**2 <= 0),
            ),
            id='phi-7-full',
        ),
    ]

KAHAN_CASES = [
        pytest.param(Clustering.NONE, 83, id='none'),
        pytest.param(Clustering.FULL, 43, id='full'),
    ]

FIVE_GENERIC_CASES = [
        pytest.param(Clustering.NONE, 563, id='none'),
        pytest.param(Clustering.FULL, 283, id='full'),
    ]

MOTZKIN_CASES = [
        pytest.param(
            Clustering.NONE,
            Or(y - 4 <= 0, y**2 - 4 * y <= 0, y**2 - 3 * y >= 0),
            id='none',
        ),
        pytest.param(
            Clustering.FULL,
            Or(y - 3 >= 0, y - 1 == 0, y <= 0, y**2 - 4 * y <= 0),
            id='full',
        ),
    ]
