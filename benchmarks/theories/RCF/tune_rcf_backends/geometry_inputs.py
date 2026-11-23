"""Local inputs and exact expected results from the geometry doctests.

[Stu99] Thomas Sturm. Real Quantifier Elimination in Geometry. Doctoral
dissertation, Universität Passau, Germany, December 1999.

Copied from ``logic1/theories/RCF/test_geometry.txt``. Call these builders
inside a fresh ``VV.push()`` scope and restore it with ``VV.pop()`` afterwards.
Construction is outside timing. The MacLane formula is retained as source
data; its QE call is commented out in the source and has no expected result.
"""

from typing import cast

from logic1.firstorder import All, And, Implies, Or, T
from logic1.theories.RCF import AtomicFormula, Clustering, Generic, VV
from logic1.theories.RCF.types import Formula


type GeometryData = tuple[Formula, Formula, list[AtomicFormula], list[AtomicFormula]]


def chou_2_1_case() -> GeometryData:
    """Return input, expected result, supplied and expected assumptions.
    """
    u1, u2, u3, x1, x2, x3, x4 = VV.get('u1', 'u2', 'u3', 'x1', 'x2', 'x3', 'x4')
    ex6 = All((x1,x2,x3,x4),
              Implies(And(u1*x1 - u1*u3 == 0,
                          u3*x2 - (u2 - u1)*x1 == 0,
                          x1*x4 - (x2 - u1)*x3 - u1*x1 == 0,
                          u3*x4 - u2*x3 == 0),
                      2*u2*x4 + 2*u3*x3 - u3**2 - u2**2 == 0))
    return ex6, u1 != 0, [], [u3 != 0]


def circumference_case(clustering: Clustering, generic: Generic,
                        assume_nonzero: bool) -> GeometryData:
    """Return input, expected result, supplied and expected assumptions.
    """
    u1, u2, u3, r, x1, t, t_prime, t1, t2 = VV.get(
        'u1', 'u2', 'u3', 'r', 'x1', 't', 't_prime', 't1', 't2')
    stu99_3_16 = Implies(And(r**2 == u1**2 + x1**2,
                             r**2 == u2**2 + (u3 - x1)**2,
                             u3 * t1 == u1 + u2,
                             u3 * t2 == u1 - u2,
                             (1 - t1 * t2) * t == t1 + t2,
                             x1 * t_prime == u1),
                         t == t_prime).all({u1, u2, u3})
    if clustering is Clustering.FULL:
        expected: Formula = cast(Formula, T)
    elif generic is Generic.FULL:
        expected = And(
            Or(u3 < 0, u1 == 0, u1**2 - u2**2 - u3**2 < 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 < 0, u1 == 0, u1**2 - u2**2 - u3**2 < 0, u1**2*u3 - u2**2*u3 - u3**3 > 0,
                And(u1**2 - 2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 < 0, u1 == 0, u1**2 - u2**2 - u3**2 > 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 < 0, u1 == 0, u1**2 - u2**2 - u3**2 > 0, u1**2*u3 - u2**2*u3 - u3**3 < 0,
                And(u1**2 - 2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 > 0, u1 == 0, u1**2 - u2**2 - u3**2 < 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 > 0, u1 == 0, u1**2 - u2**2 - u3**2 < 0, u1**2*u3 - u2**2*u3 - u3**3 < 0,
                And(u1**2 - 2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 > 0, u1 == 0, u1**2 - u2**2 - u3**2 > 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 > 0, u1 == 0, u1**2 - u2**2 - u3**2 > 0, u1**2*u3 - u2**2*u3 - u3**3 > 0,
                And(u1**2 - 2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)))
    else:
        expected = And(
            Or(u3 < 0, u1**2 - u2**2 - u3**2 <= 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 < 0, u1**2 - u2**2 - u3**2 <= 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, And(u1**2 -
                2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 < 0, u1**2 - u2**2 - u3**2 >= 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 < 0, u1**2 - u2**2 - u3**2 >= 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, And(u1**2 -
                2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 > 0, u1**2 - u2**2 - u3**2 <= 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 > 0, u1**2 - u2**2 - u3**2 <= 0, u1**2*u3 - u2**2*u3 - u3**3 < 0, And(u1**2 -
                2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)),
            Or(u3 > 0, u1**2 - u2**2 - u3**2 >= 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, u1**4 -
                2*u1**2*u2**2 + 2*u1**2*u3**2 + u2**4 + 2*u2**2*u3**2 + u3**4 <= 0),
            Or(u3 > 0, u1**2 - u2**2 - u3**2 >= 0, u1**2*u3 - u2**2*u3 - u3**3 > 0, And(u1**2 -
                2*u1*u2 + u2**2 + u3**2 != 0, u1**2 + 2*u1*u2 + u2**2 + u3**2 != 0)))
    if generic is Generic.FULL:
        expected_assumptions: list[AtomicFormula] = [u3 != 0, u1**2 - u2**2 - u3**2 != 0]
    else:
        expected_assumptions = [u3 != 0, u1 != 0]
    assumptions: list[AtomicFormula] = [u1 != 0] if assume_nonzero else []
    return stu99_3_16, expected, assumptions, expected_assumptions


def maclane_input() -> Formula:
    """Construct the MacLane input whose source QE call is inactive.
    """
    xb, yb, xc, yc, xd, yd, xe, ye, xf, yf, xg, yg, xh, yh = VV.get(
        'xb', 'yb', 'xc', 'yc', 'xd', 'yd', 'xe', 'ye', 'xf', 'yf', 'xg', 'yg', 'xh', 'yh')
    stu99_3_20 = Implies(And(xh*yc - xc*yh == 0,
                             xg*yf - xf*yg == 0,
                             xb*ye - xc*ye + xe*yc - xb*yc == 0,
                             xb*yh - xg*yh + xh*yg - xb*yg == 0,
                             xc*yf - xd*yf - xf*yc + xd*yc == 0,
                             xd*yg - xe*yg + xg*ye - xd*ye == 0,
                             xe*yh - xf*yh + xh*yf - xe*yf - xh*ye + xf*ye == 0),
                         xb*yc == 0).all({xb, yb, xc, yc, xd, yd})
    return stu99_3_20
