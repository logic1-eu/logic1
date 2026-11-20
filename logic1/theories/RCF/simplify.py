"""This module implements *deep simplification* for Real Closed Fields by
generating and propagating internal representations during recursion. It extends
the *standard simplifier* for Ordered Fields proposed in [DolzmannSturm-1997]_.
In particular, the simplification strategies described under
:attr:`Options.implicit_ranges`, :attr:`Options.lift`, and
:attr:`Options.substitute` were not part of the original standard simplifier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
from operator import xor
from typing import Collection, Iterable, Iterator, Optional, Self

from gmpy2 import mpq, sign

from logic1 import abc
from logic1.firstorder import And, _F, Not, Or, _T
from logic1.theories.RCF.atomic import AtomicFormula, Eq, Ge, Le, Gt, Lt, Ne
from logic1.theories.RCF.definite import Definite
from logic1.theories.RCF.substitution import _SubstValue, _Substitution  # type: ignore
from logic1.theories.RCF.term import CACHE_SIZE, SortKey, Term, Variable
from logic1.theories.RCF.types import Formula, Number

from logic1.theories.RCF.range import EndPoint, EP_INF, EP_ZERO, _Range, RANGE_R  # type: ignore
from logic1.support.tracing import trace  # noqa


@dataclass(frozen=True)
class Options(abc.simplify.Options):
    """Options for :class:`.Simplify` and the functions :func:`.simplify` and
    :func:`.is_valid` based on it. Implements the abstract class
    :class:`.abc.simplify.Options`.
    """

    explode_always: bool = True
    r"""Simplification can split certain atomic formulas built from products
    or square sums:

    .. admonition:: Example

        1. :math:`ab = 0` is equivalent to :math:`a = 0 \lor b = 0`

           :math:`a^2 + b^2 \neq 0` is equivalent to :math:`a \neq 0 \lor b \neq 0`

        2. :math:`ab \neq 0` is equivalent to :math:`a \neq 0 \land b \neq 0`

           :math:`a^2 + b^2 = 0` is equivalent to :math:`a = 0 \land b = 0`

    With ``explode_always=False`` the splittings in "1." are applied only within
    disjunctions and the ones in "2." are applied only within conjunctions. This
    keeps the terms more complex but the Boolean structure simpler.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b, c = VV.get('a', 'b', 'c')
    >>> simplify(And(a * b == 0, c == 0))
    And(c == 0, Or(b == 0, a == 0))
    >>> simplify(And(a * b == 0, c == 0), explode_always=False)
    And(c == 0, a*b == 0)
    >>> simplify(Or(a * b == 0, c == 0), explode_always=False)
    Or(c == 0, b == 0, a == 0)
    """

    implicit_ranges: bool = True
    """By default, the simplifier uses explicit numerical bounds on variables,
    algebraic knowledge like non-negativity of squares, and interval arithmetic
    to derive bounds on complex terms. Turning this off via
    ``implicit_ranges=False`` reduces the computation time at the price of less
    simplification.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> x, y, z = VV.get('x', 'y', 'z')
    >>> phi = And(10 < x, x < 100, Or(z == 0, And(x*y**2 + x**2 > 0)))
    >>> simplify(phi)
    And(x - 100 < 0, x - 10 > 0)
    >>> simplify(phi, implicit_ranges=False)
    And(x - 100 < 0, x - 10 > 0, Or(z == 0, x*y**2 + x**2 > 0))
    """

    lift: bool = True
    """By default, the simplifier produces atoms with left hand sides that are
    primitive polynomials over the integers. With ``lift=False``, monic
    polynomials over the rationals are produced instead.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> x = VV['x']
    >>> phi = 4 * x**2 == 1
    >>> simplify(phi)
    Or(2*x - 1 == 0, 2*x + 1 == 0)
    >>> simplify(phi, lift=False)
    Or(x - 1/2 == 0, x + 1/2 == 0)

    The name of the option refers to the notion of "lifting" polynomials over
    the rationals to polynomials over the integers.
    """

    prefer_order: bool = True
    r"""One can sometimes equivalently choose between ordering inequalities and
    disequalities.

    .. admonition:: Example

        * :math:`a > 0 \lor (b = 0 \land a < 0)` is equivalent to
          :math:`a > 0 \lor (b = 0 \land a \neq 0)`
        * :math:`a \geq 0 \land (b = 0 \lor a > 0)` is equivalent to
          :math:`a \geq 0 \land (b = 0 \lor a \neq 0)`

    By default, the left hand sides in the Example are preferred. With
    ``prefer_order=False`` the right hand sides are preferred.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b = VV.get('a', 'b')
    >>> simplify(And(a >= 0, Or(b == 0, a > 0)))
    And(a >= 0, Or(b == 0, a > 0))
    >>> simplify(And(a >= 0, Or(b == 0, a != 0)))
    And(a >= 0, Or(b == 0, a > 0))
    >>> simplify(And(a >= 0, Or(b == 0, a > 0)), prefer_order=False)
    And(a >= 0, Or(b == 0, a != 0))
    >>> simplify(And(a >= 0, Or(b == 0, a != 0)), prefer_order=False)
    And(a >= 0, Or(b == 0, a != 0))

    The choice depends on the user's preference and the context. On the one
    hand, ordering inequalities can be considered more natural than
    disequalities in algebraic contexts. On the other hand ordering inequalities
    can be more informative, e.g., when the user is interested in the sign of a
    term. More generally, they have smaller satisfying sets.
    """

    prefer_weak: bool = False
    r"""One can sometimes equivalently choose between strict and weak inequalities.

    .. admonition:: Example

        * :math:`a = 0 \lor (b = 0 \land a \geq 0)` is equivalent to
          :math:`a = 0 \lor (b = 0 \land a > 0)`
        * :math:`a \neq 0 \land (b = 0 \lor a \geq 0)` is equivalent to
          :math:`a \neq 0 \land (b = 0 \lor a > 0)`

    By default, the right hand sides in the Example are preferred. With
    ``prefer_weak=True`` the left hand sides are preferred.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b = VV.get('a', 'b')
    >>> simplify(And(a != 0, Or(b == 0, a >= 0)))
    And(a != 0, Or(b == 0, a > 0))
    >>> simplify(And(a != 0, Or(b == 0, a > 0)))
    And(a != 0, Or(b == 0, a > 0))
    >>> simplify(And(a != 0, Or(b == 0, a >= 0)), prefer_weak=True)
    And(a != 0, Or(b == 0, a >= 0))
    >>> simplify(And(a != 0, Or(b == 0, a > 0)), prefer_weak=True)
    And(a != 0, Or(b == 0, a >= 0))

    The default has been chosen because strict inequalities are more informative
    than weak ones, e.g., when the user is interested in the sign of a term.
    More generally, they have smaller satisfying sets. It is noteworthy that
    weak inequalities are preferable for the elimination of existential
    quantifiers via virtual substitution.
    """

    substitute: int = 2
    r"""
    .. admonition:: Example

        Consider the formula :math:`\phi` given by :math:`d = 2 \land
        4b - 3c = 0 \land a + b + c + d \geq 0`.

        1. :math:`\phi` is equivalent to :math:`d = 2 \land 4b - 3c = 0 \land
           a + b + c + 2 \geq 0`, substituting the value :math:`d = 2` wherever
           adequate.
        2. Going further, :math:`\phi` is also equivalent to :math:`d = 2 \land
           4b - 3c = 0 \land 4a + 7c + 8 \geq 0` additionally substituting the
           monomial :math:`b = \frac{3}{4} c` wherever adequate.

    The default is ``substitute=2``, which means that both these simplifications
    are applied. With ``substitute=1``, only values are substituted. With
    ``substitute=0`` neither of these simplifications is applied.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b, c, d = VV.get('a', 'b', 'c', 'd')
    >>> phi = And(d == 2, 4*b - 3*c == 0, a + b + c + d >= 0)
    >>> simplify(phi, substitute=0)
    And(d - 2 == 0, 4*b - 3*c == 0, a + b + c + d >= 0)
    >>> simplify(phi, substitute=1)
    And(d - 2 == 0, 4*b - 3*c == 0, a + b + c + 2 >= 0)
    >>> simplify(phi)
    And(d - 2 == 0, 4*b - 3*c == 0, 4*a + 7*c + 8 >= 0)

    Lower values of ``substitute`` reduce the computation time at the price of
    less simplification.
    """


@dataclass
class _BasicKnowledge:

    term: Term
    range: _Range

    def __post_init__(self) -> None:
        assert self.term.lc() == 1, self
        assert self.term.constant_coefficient() == 0

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.term!r}, {self.range!r})'

    def __str__(self) -> str:
        return f'{self.__class__.__name__}({self.term}, {self.range})'

    def as_atoms(self, ref_range: _Range, gand: type[And | Or], options: Options) \
            -> list[AtomicFormula]:
        L: list[AtomicFormula] = []
        # range_ cannot be empty because the construction of an empty range
        # raises a ValueError.
        this_range = self.range
        if this_range.is_point():
            # Pick the one point of this_range.
            q = this_range.start
            assert q.finite_value is not None
            if ref_range.is_point():
                assert q == ref_range.start
                # throw away the point q, which is equal to the point
                # described by ref_range
            else:
                assert q in ref_range, f'{q=!s}, {ref_range=!s}'
                # When gand is And, the equation q = 0 is generally
                # preferable. Otherwise, q = 0 would become q != 0
                # via subsequent negation, and we want to take
                # options.prefer_order into consideration.
                if options.prefer_order and gand is Or:
                    if q == ref_range.start:
                        assert not ref_range.lopen
                        L.append(Le(self.term - q.finite_value, 0))
                    elif q == ref_range.end:
                        assert not ref_range.ropen
                        L.append(Ge(self.term - q.finite_value, 0))
                    else:
                        L.append(Eq(self.term - q.finite_value, 0))
                else:
                    L.append(Eq(self.term - q.finite_value, 0))
        else:
            # print(f'{t=}, {ref_ivl=}, {ivl=}')
            #
            # We know that ref_range is a proper interval, too, because
            # this_range is a subset of ref_range.
            assert not ref_range.is_point()
            if ref_range.start < this_range.start:
                try:
                    assert this_range.start.finite_value is not None, (this_range, ref_range, gand)
                except AttributeError:
                    raise AttributeError((f'{this_range.start=}'))
                if this_range.start in ref_range.exc:
                    # When gand is Or, weak and strong are dualized via
                    # subsequent negation.
                    if xor(options.prefer_weak, gand is Or):
                        L.append(Ge(self.term - this_range.start.finite_value, 0))
                    else:
                        L.append(Gt(self.term - this_range.start.finite_value, 0))
                else:
                    if this_range.lopen:
                        L.append(Gt(self.term - this_range.start.finite_value, 0))
                    else:
                        L.append(Ge(self.term - this_range.start.finite_value, 0))
            elif ref_range.start == this_range.start:
                if not ref_range.lopen and this_range.lopen:
                    assert this_range.start.finite_value is not None
                    # When gand is Or, Ne will become Eq via subsequent
                    # nagation. This is generally preferable.
                    if options.prefer_order and gand is And:
                        L.append(Gt(self.term - this_range.start.finite_value, 0))
                    else:
                        L.append(Ne(self.term - this_range.start.finite_value, 0))
            else:
                assert False, f'{ref_range=!s}, {this_range=!s}'
            if this_range.end < ref_range.end:
                assert this_range.end.finite_value is not None
                if this_range.end in ref_range.exc:
                    # When gand is Or, weak and strong are dualized via
                    # subsequent negation.
                    if xor(options.prefer_weak, gand is Or):
                        L.append(Le(self.term - this_range.end.finite_value, 0))
                    else:
                        L.append(Lt(self.term - this_range.end.finite_value, 0))
                else:
                    if this_range.ropen:
                        L.append(Lt(self.term - this_range.end.finite_value, 0))
                    else:
                        L.append(Le(self.term - this_range.end.finite_value, 0))
            elif ref_range.end == this_range.end:
                if not ref_range.ropen and this_range.ropen:
                    assert this_range.end.finite_value is not None
                    # When gand is Or, Ne will become Eq via subsequent
                    # nagation. This is generally preferable.
                    if options.prefer_order and gand is And:
                        L.append(Lt(self.term - this_range.end.finite_value, 0))
                    else:
                        L.append(Ne(self.term - this_range.end.finite_value, 0))
            else:
                assert False
        for q in this_range.exc:
            if q not in ref_range.exc:
                L.append(Ne(self.term - q.finite_value, 0))
        return L

    def as_subst_values(self, level: int) -> tuple[_SubstValue, _SubstValue]:
        assert self.is_substitution(level)
        mons = self.term.monomials()
        if len(mons) == 1:
            assert self.range.start.finite_value is not None
            return (_SubstValue(mpq(1), self.term.as_variable()),
                    _SubstValue(self.range.start.finite_value, None))
        else:
            x1 = mons[0].as_variable()
            x2 = mons[1].as_variable()
            c1 = self.term.monomial_coefficient(x1)
            c2 = self.term.monomial_coefficient(x2)
            return (_SubstValue(c1, x1), _SubstValue(-c2, x2))

    def is_substitution(self, level: int) -> bool:
        assert level in range(3)
        if level >= 1:
            if not self.range.is_point():
                return False
            mons = self.term.monomials()
            if len(mons) == 1:
                return mons[0].is_variable()
        if level >= 2:
            if len(mons) == 2:
                return mons[0].is_variable() and mons[1].is_variable() and self.range.start == EP_ZERO
        return False

    def reduce(self, G: Iterable[Term]) -> Optional[Self]:
        t = self.term.reduce(G)
        if t.is_constant():
            if EndPoint(t.constant_coefficient()) in self.range:
                return None
            raise InternalRepresentation.Inconsistent()
        lc = t.lc()
        t /= lc
        q = t.constant_coefficient()
        t -= q
        range_ = self.range.transform(1 / lc, -q)
        return self.__class__(t, range_)

    @classmethod
    def from_atom(cls, atom: AtomicFormula) -> Self:
        r"""Convert AtomicFormula into _BasicKnowledge.

        We assume that :data:`f` has gone through :meth:`_simpl_at` so that
        its left hand side is monic and its right hand side is zero.

        >>> from logic1.theories.RCF import VV
        >>> a, b = VV.get('a', 'b')
        >>> f = a**2 + mpq(1,2)*a*b - 6*b**2 + mpq(1,3) <= 0
        >>> print(_BasicKnowledge.from_atom(f))
        _BasicKnowledge(a^2 + 1/2*a*b - 6*b^2, (-oo, -1/3])
        """
        rel = atom.op
        lhs = atom.lhs
        q = -lhs.constant_coefficient()
        term = lhs + q
        ep = EndPoint(q)
        # rel is the relation of atom, term is the monic parametric part, and q
        # is the negative constant coefficient.
        if rel is Eq:
            range_ = _Range(False, ep, ep, False, set())
        elif rel is Ne:
            range_ = _Range(True, -EP_INF, EP_INF, True, {ep})
        elif rel is Ge:
            range_ = _Range(False, ep, EP_INF, True, set())
        elif rel is Le:
            range_ = _Range(True, -EP_INF, ep, False, set())
        elif rel is Gt:
            range_ = _Range(True, ep, EP_INF, True, set())
        elif rel is Lt:
            range_ = _Range(True, -EP_INF, ep, True, set())
        else:
            assert False, rel
        bknowl = cls(term, range_)
        # This classmethod is essentially a constructor. We eventually call
        # __post_init__() instead of adding assertion earlier.
        bknowl.__post_init__()
        return bknowl


@dataclass
class _Knowledge:

    # Use SortKey as the key in the dictionary for efficient term comparison.

    options: Options
    dict_: dict[SortKey, _Range] = field(default_factory=dict)

    def __iter__(self) -> Iterator[_BasicKnowledge]:
        # Used in InternalRepresentation.extract().
        for key in self.dict_:
            yield _BasicKnowledge(key.term, self.get(key.term))

    def __str__(self) -> str:
        entries = [str(key) + ' in ' + str(range) for key, range in self.dict_.items()]
        return f'{{{", ".join(entries)}}}'

    def add(self, bknowl: _BasicKnowledge) -> None:
        bknowl = self.prune(bknowl)
        self.dict_[bknowl.term.sort_key()] = bknowl.range

    def copy(self) -> Self:
        return self.__class__(self.options, self.dict_.copy())

    def get(self, term: Term) -> _Range:
        explicit_range = self.dict_.get(term.sort_key(), RANGE_R)
        if not self.options.implicit_ranges:
            return explicit_range
        if term.is_variable():
            return explicit_range
        implicit_range = self._term_as_range(term)
        try:
            return explicit_range.intersection(implicit_range)
        except ValueError:
            raise InternalRepresentation.Inconsistent()

    def is_known(self, bknowl: _BasicKnowledge) -> bool:
        """Return True iff bknowl can be derived from self. Raise Inconsistent
        when detecting that bknowl.range would become empty.
        """
        bknowl = self.prune(bknowl)
        return self.get(bknowl.term) != bknowl.range

    def prune(self, bknowl: _BasicKnowledge) -> _BasicKnowledge:
        """Prune bknowl via intersection with self. Raise Inconsistent if
        bknowl.range would become empty.
        """
        range_ = self.get(bknowl.term)
        try:
            range_ = range_.intersection(bknowl.range)
        except ValueError:
            raise InternalRepresentation.Inconsistent()
        return bknowl.__class__(bknowl.term, range_)

    def reduce(self, G: Collection[Term]) -> Self:
        """Reduce all _BasicKnowledge.term in self modulo G. There is no
        Gröbner basis computed here.
        """
        knowl = self.__class__(self.options)
        for bknowl in self:
            maybe_bknowl = bknowl.reduce(G)
            if maybe_bknowl is None:
                continue
            knowl.add(maybe_bknowl)
        return knowl

    def _term_as_range(self, f: Term) -> _Range:
        """
        >>> from logic1.theories.RCF import VV
        >>> x, y = VV.get('x', 'y')
        >>> K = _Knowledge(Options())
        >>> print(K._term_as_range(Term(0)))
        [0, 0]
        >>> print(K._term_as_range(x))
        (-oo, oo)
        >>> f = x**2 + y**2
        >>> print(K._term_as_range(f))
        [0, oo)
        >>> g = -x**2 - y**2 - 1
        >>> print(K._term_as_range(g))
        (-oo, -1]
        >>> h = (x - y) ** 2
        >>> print(K._term_as_range(h))
        (-oo, oo)
        >>> K = _Knowledge(Options(),
        ...                {x.sort_key(): _Range(True, EP_ZERO, EP_INF, True),
        ...                 y.sort_key(): _Range(True, -EP_INF, EP_ZERO, True)})
        >>> print(K._term_as_range(h))
        (0, oo)
        >>> K = _Knowledge(Options(),
        ...                {x.sort_key(): _Range(True, -EP_INF, EP_ZERO, False),
        ...                 y.sort_key(): _Range(False, EP_ZERO, EP_INF, True)})
        >>> print(K._term_as_range(h,))
        [0, oo)
        """
        # This is a hotspot. Code has been tuned by TS in the course of
        # benchmarking MTP3 with Xopt.
        poly_result = _Range.from_constant(EP_ZERO)
        for monomial, coefficient in f.summands():
            term_result = _Range.from_constant(EndPoint(coefficient))
            for variable, exponent in monomial.items():
                # We know exponent != 0, and exponentiaton by 1 is implemented
                # sufficiently efficient.
                power = self.dict_.get(variable.sort_key(), RANGE_R) ** exponent
                term_result *= power
                if term_result == RANGE_R:
                    return RANGE_R
            poly_result += term_result
            if poly_result == RANGE_R:
                return RANGE_R
        return poly_result

@dataclass
class InternalRepresentation(
        abc.simplify.InternalRepresentation[AtomicFormula, Term, Variable, int]):
    """Implements the abstract methods
    :meth:`add() <.abc.simplify.InternalRepresentation.add>`,
    :meth:`extract() <.abc.simplify.InternalRepresentation.extract>`, and
    :meth:`next_() <.abc.simplify.InternalRepresentation.next_>`
    of its super class :class:`.abc.simplify.InternalRepresentation`. Required
    by :class:`.RCF.simplify.Simplify` for instantiating the type variable
    :data:`.abc.simplify.ρ` of :class:`.abc.simplify.Simplify`.
    """
    _options: Options
    _knowl: _Knowledge
    _subst: _Substitution

    def __init__(self, _options: Options, _knowl: Optional[_Knowledge] = None,
                 _subst: Optional[_Substitution] = None) -> None:
        self._options = _options
        self._knowl = _knowl or _Knowledge(_options)
        self._subst = _subst or _Substitution()
        assert self._options == self._knowl.options

    def __str__(self) -> str:
        return f'InternalRepresentation({self._knowl=!s}, {self._subst=!s})'

    def add(self, gand: type[And | Or], atoms: Iterable[AtomicFormula]) -> abc.simplify.RESTART:
        """Implements the abstract method :meth:`.abc.simplify.InternalRepresentation.add`.
        """
        if gand is Or:
            atoms = (atom.to_complement() for atom in atoms)
        restart = abc.simplify.RESTART.NONE
        for atom in atoms:
            # print(f'{atom=}')
            # print(f'{self=}')
            # assert all(v not in self._subst.as_dict() for v in atom.fvars())
            assert not atom.lhs.is_constant()
            assert atom.lhs.lc() == 1, atom
            maybe_bknowl = _BasicKnowledge.from_atom(atom).reduce(self._subst.as_gb())
            if maybe_bknowl is None:
                continue
            bknowl = self._knowl.prune(maybe_bknowl)
            if self._knowl.is_known(maybe_bknowl):
                if bknowl.is_substitution(self._options.substitute):
                    self._propagate(bknowl)
                    restart = abc.simplify.RESTART.ALL
                else:
                    self._knowl.add(bknowl)
                    if restart is not abc.simplify.RESTART.ALL:
                        restart = abc.simplify.RESTART.OTHERS
            # print(f'{self=}')
            # print()
        return restart

    def extract(self, gand: type[And | Or], ref: Self) -> list[AtomicFormula]:
        """Implements the abstract method :meth:`.abc.simplify.InternalRepresentation.extract`.
        """
        knowl = ref._knowl.reduce(self._subst.as_gb())
        # print(f'extract: {ref=!s}\n'
        #       f'         {self=!s}\n'
        #       f'         {knowl=!s}')
        L: list[AtomicFormula] = []
        for bknowl in self._knowl:
            ref_range = knowl.get(bknowl.term)
            if self._options.implicit_ranges:
                if not bknowl.term.is_variable():
                    implicit_range = self._knowl._term_as_range(bknowl.term)
                    try:
                        ref_range = ref_range.intersection(implicit_range)
                    except ValueError:
                        raise InternalRepresentation.Inconsistent()
            L.extend(bknowl.as_atoms(ref_range, gand, self._options))
        # print(f'{L=!s}')
        known_subst = ref._subst.copy()
        # print(f'{known_subst=}')
        items = sorted(self._subst, key=lambda item: Term.sort_key(item[0]))
        for var, val in items:
            if known_subst.is_redundant(_SubstValue(mpq(1), var), val):
                continue
            known_subst.union(_SubstValue(mpq(1), var), val)
            # print(f'{known_subst=}')
            G = self._subst.as_gb(ignore=var)
            knowl = ref._knowl.reduce(G)
            if val.variable is None:
                t: Term = var
                q = val.coefficient
            else:
                t = var - val.as_term()
                q = mpq(0)
            if self._options.prefer_order and gand is Or:
                ref_range = knowl.get(t)
                if EndPoint(q) == ref_range.start:
                    assert not ref_range.lopen
                    L.append(Le(t - q, 0))
                elif EndPoint(q) == ref_range.end:
                    assert not ref_range.ropen
                    L.append(Ge(t - q, 0))
                else:
                    L.append(Eq(t - q, 0))
            else:
                L.append(Eq(t - q, 0))
        if gand is Or:
            L = [atom.to_complement() for atom in L]
        return L

    def next_(self, remove: Optional[Variable] = None) -> Self:
        """Implements the abstract method :meth:`.abc.simplify.InternalRepresentation.next_`.
        """
        if remove is None:
            knowl = self._knowl.copy()
            subst = self._subst.copy()
        else:
            knowl = _Knowledge(self._options)
            for bknowl in self._knowl:
                if remove not in bknowl.term.vars():
                    knowl.add(bknowl)
            subst = _Substitution()
            for var, val in self._subst:
                if var != remove and (val.variable is None or val.variable != remove):
                    subst.union(_SubstValue(mpq(1), var), val)
        return self.__class__(self._options, knowl, subst)

    def _propagate(self, bknowl: _BasicKnowledge) -> None:
        # print(f'_propagate: {self=}, {bknowl=}')
        assert bknowl.is_substitution(self._options.substitute)
        stack = [bknowl]
        while stack:
            for bknowl in stack:
                val1, val2 = bknowl.as_subst_values(self._options.substitute)
                self._subst.union(val1, val2)
            stack = []
            self._knowl = self._knowl.reduce(self._subst.as_gb())
            for bknowl in self._knowl:
                if bknowl.is_substitution(self._options.substitute):
                    stack.append(bknowl)

    def restart(self, ir: Self) -> Self:
        """Overrides the method :meth:`.abc.simplify.InternalRepresentation.restart`.
        """
        result = self.next_()
        for var, val in ir._subst:
            if val.variable is None:
                t: Term = var
                q = val.coefficient
            else:
                t = var - val.coefficient * val.variable
                q = mpq(0)
            range_ = _Range.from_constant(EndPoint(q))
            bknowl = _BasicKnowledge(t, range_)
            result._propagate(bknowl)
        return result

    def transform_atom(self, atom: AtomicFormula) -> AtomicFormula:
        """Apply the substitution part of ``self`` to atom. The result is an atom
        with monic left hand side and zero right hand side. Overrides the method
        :meth:`.abc.simplify.InternalRepresentation.transform_atom`.
        """
        G = self._subst.as_gb()
        assert atom.rhs == 0
        lhs = atom.lhs.reduce(G)
        if lhs.is_constant():
            return Eq(0, 0) if atom.op(lhs, 0) else Eq(1, 0)
        # At the time of writing this procedure _simpl_at is applied to the
        # result immediately. Nevertheless, we keep the left hand side monic
        # also here.
        if lhs.lc() < 0:
            op = atom.op.converse()
            lhs = -lhs
        else:
            op = atom.op
        return op(lhs / lhs.lc(), 0)


@dataclass(frozen=True)
class Simplify(abc.simplify.Simplify[
        AtomicFormula, Term, Variable, Number, InternalRepresentation, Options]):
    """Deep simplification following [DolzmannSturm-1997]_. Implements the
    abstract methods :meth:`create_initial_representation
    <.abc.simplify.Simplify.create_initial_representation>` and :meth:`simpl_at
    <.abc.simplify.Simplify.simpl_at>` of its super class
    :class:`.abc.simplify.Simplify`.

    The simplifier should be called via the function :func:`.simplify`. In
    addition, this class inherits :meth:`.abc.simplify.Simplify.is_valid`, which
    should be called via the function :func:`.is_valid`.
    """

    _options: Options = field(default_factory=Options)

    def create_initial_representation(self, assume: Iterable[AtomicFormula]) \
            -> InternalRepresentation:
        """Implements the abstract method
        :meth:`.abc.simplify.Simplify.create_initial_representation`.
        """
        ir = InternalRepresentation(_options=self._options)
        for atom in assume:
            simplified_atom = self._simpl_at(atom, And, explode_always=False)
            if Formula.is_atomic(simplified_atom):
                ir.add(And, [simplified_atom])
            elif Formula.is_and(simplified_atom):
                args = simplified_atom.args
                assert all(isinstance(arg, AtomicFormula) for arg in args)
                ir.add(And, args)
            elif Formula.is_true(simplified_atom):
                continue
            elif Formula.is_false(simplified_atom):
                raise InternalRepresentation.Inconsistent()
            else:
                assert False, simplified_atom
        return ir

    def _post_process(self, f: Formula) -> Formula:
        """
        >>> from logic1.theories.RCF import *
        >>> x, y = VV.get('x', 'y')
        >>> simplify(8*x + 12*y == 4)
        2*x + 3*y - 1 == 0
        >>> simplify(8*x + 12*y == 4, lift=False)
        x + 3/2*y - 1/2 == 0
        """
        @lru_cache(maxsize=CACHE_SIZE)
        def lift_atom(atom: AtomicFormula) -> AtomicFormula:
            return atom.op(atom.lhs / atom.lhs.content(), 0)

        if self._options.lift is False:
            return f
        return f.traverse(map_atoms=lift_atom, sort_levels=True)

    def simpl_at(self, atom: AtomicFormula, context: Optional[type[And] | type[Or]]) -> Formula:
        """Implements the abstract method
        :meth:`.abc.simplify.Simplify.simpl_at`.
        """
        # MyPy does not recognize that And[Any, Any, Any] is an instance of
        # Hashable. https://github.com/python/mypy/issues/11470
        return self._simpl_at(
            atom, context, self._options.explode_always)  # type: ignore[arg-type]

    @lru_cache(maxsize=CACHE_SIZE)
    def _simpl_at(self,
                  atom: AtomicFormula,
                  context: Optional[type[And] | type[Or]],
                  explode_always: bool) -> Formula:
        """Simplify atomic formula.

        >>> from logic1.theories.RCF import VV
        >>> a, b = VV.get('a', 'b')
        >>> simplify(-6 * (a+b)**2 + 3 <= 0)
        2*a**2 + 4*a*b + 2*b**2 - 1 >= 0
        """
        def _simpl_at_eq_ne(rel: type[Eq | Ne], lhs: Term) -> Formula:

            def split_definite(term):
                args = []
                for _, power_product in term:
                    if explode_always:
                        args.append(fac_junctor(*(rel(v, 0) for v in power_product.vars())))
                    else:
                        args.append(rel(prod(power_product.vars()), 0))
                return definite_junctor(*args)

            if rel is Eq:
                definite_junctor: type[And | Or] = And
                fac_junctor: type[And | Or] = Or
            else:
                assert rel is Ne
                definite_junctor = Or
                fac_junctor = And
            definite = lhs.is_definite()
            # Definiteness tests on original left hand side
            if definite in (Definite.NEGATIVE, Definite.POSITIVE):
                return definite_junctor.definite_element()
            _, factors = lhs.factor()
            square_free_lhs = Term(1)
            for factor in factors:
                # factors need not be checked for definiteness because there
                # will be a recursive call of simplify.
                square_free_lhs *= factor
            # Definiteness tests on square-free part:
            square_free_definite = square_free_lhs.is_definite()
            if square_free_definite in (Definite.NEGATIVE, Definite.POSITIVE):
                return definite_junctor.definite_element()
            if explode_always or context == definite_junctor:
                if square_free_definite in (Definite.NEGATIVE_SEMI, Definite.POSITIVE_SEMI):
                    return split_definite(square_free_lhs)
                if definite in (Definite.NEGATIVE_SEMI, Definite.POSITIVE_SEMI):
                    return split_definite(lhs)
            if explode_always or context == fac_junctor:
                args = (rel(factor, 0) for factor in factors)
                return fac_junctor(*args)
            return rel(square_free_lhs, 0)

        def _simpl_at_ge(lhs: Term) -> Formula:

            def definiteness_test(f: Term) -> Optional[Formula]:
                definite = f.is_definite()
                if definite in (Definite.POSITIVE, Definite.POSITIVE_SEMI):
                    return _T()
                if definite is Definite.NEGATIVE:
                    return _F()
                if definite is Definite.NEGATIVE_SEMI:
                    return _simpl_at_eq_ne(Eq, f)
                if definite is Definite.UNKNOWN:
                    return None
                assert False

            # Definiteness tests on original left hand side:
            hit = definiteness_test(lhs)
            if hit is not None:
                return hit
            # Factorize
            unit, factors = lhs.factor()
            sgn = sign(unit)
            even_factors = []
            even_factor = Term(1)
            odd_factor = Term(1)
            for factor, multiplicity in factors.items():
                if factor.is_definite() is Definite.POSITIVE:
                    continue
                if multiplicity % 2 == 0:
                    even_factors.append(factor)
                    even_factor *= factor
                else:
                    odd_factor *= factor
            remaining_squarefree_part = odd_factor * even_factor
            # Definiteness tests on factorization
            if (sgn * odd_factor).is_definite() in (Definite.POSITIVE, Definite.POSITIVE_SEMI):
                return _T()
            if (sgn * odd_factor).is_definite() is Definite.NEGATIVE:
                return _simpl_at_eq_ne(Eq, even_factor)
            if (sgn * odd_factor).is_definite() is Definite.NEGATIVE_SEMI:
                return _simpl_at_eq_ne(Eq, sgn * remaining_squarefree_part)
            hit = definiteness_test(sgn * remaining_squarefree_part)
            # Definiteness tests on signed remaining squarefree part:
            if hit is not None:
                return hit
            # All definiteness tests have failed.
            rel = Ge if sgn == 1 else Le
            if explode_always or context is Or:
                odd_part = rel(odd_factor, 0)
                even_part = (Eq(f, 0) for f in even_factors)
                return Or(odd_part, *even_part)
            return rel(remaining_squarefree_part * even_factor, 0)

        lhs = atom.lhs - atom.rhs
        if lhs.is_constant():
            # In the following if-condition, the __bool__ method of atom.op
            # will be called.
            return _T() if atom.op(lhs, 0) else _F()
        if isinstance(atom, Eq):
            return _simpl_at_eq_ne(Eq, lhs)
        if isinstance(atom, Ne):
            return _simpl_at_eq_ne(Ne, lhs)
        if isinstance(atom, Ge):
            return _simpl_at_ge(lhs)
        if isinstance(atom, Le):
            return _simpl_at_ge(-lhs)
        if isinstance(atom, Gt):
            if context is not None:
                context = context.dual()
            return Not(_simpl_at_ge(-lhs)).to_nnf()
        if isinstance(atom, Lt):
            if context is not None:
                context = context.dual()
            return Not(_simpl_at_ge(lhs)).to_nnf()
        assert False, atom


def simplify(f: Formula, assume: Iterable[AtomicFormula] = [], **options) -> Formula:
    """This is the primary simplification function for ``f`` modulo ``assume``.
    Note that assumptions do not affect bound variables.

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b = VV.get('a', 'b')
    >>> simplify(Ex(a, And(a > 5, b > 10)), assume=[a > 10, b > 20])
    Ex(a, a - 5 > 0)

    .. seealso::

      :class:`.Options`
        for the options that can be passed to this function. With the
        documentation of the options you also find further simplification
        examples.
      :class:`.Simplify`
        Its inherited method :meth:`.Simplify.simplify` is wrapped by this
        function.
    """
    return Simplify(Options(**options)).simplify(f, assume)


def is_valid(f: Formula, assume: Iterable[AtomicFormula] = [], **options) -> Optional[bool]:
    """Simplification-based heuristic test for validity and unsatisfiability of
    a formula.

    .. admonition:: Mathematical definition

        A formula is *valid* if it is true for all values of its free variables.
        A formula is *unsatisfiable* if it is false for all values of its free
        variables.

    This function provides an efficient heuristic test whether ``f``
    is valid or unsatisfiable modulo ``assume``:

    * If the simplifier yields :data:`.T`, then ``f`` is valid and
      :obj:`.True` is returned.

    * If the simplifier yields :data:`.F`, then ``f`` is unsatisfiable and
      :obj:`.False` is returned.

    Otherwise, :obj:`None` is returned, which means "don't know". The
    ``**options`` are passed to the simplifier.

    .. rubric:: Some examples

    >>> from logic1.firstorder import *
    >>> from logic1.theories.RCF import *
    >>> a, b, c = VV.get('a', 'b', 'c')

    Valid:

    >>> is_valid(a * b**2 + c**2 >= 0, assume=[a > 0])
    True

    Validity holds but cannot be detected via the simplifier:

    >>> is_valid((a - c) * b**2 + c**2 >= 0, assume=[a > c])  # returns None

    Neither valid nor unsatisfiable:

    >>> is_valid(a > 0)

    Unsatisfiable:

    >>> is_valid(3 * b**2 + c**2 < 0)
    False

    .. seealso::

      :class:`.Options`
        for the options recognized by this function.
      :class:`.Simplify`
        Its inherited method :meth:`.Simplify.is_valid` is wrapped by this
        function.
    """
    return Simplify(Options(**options)).is_valid(f, assume)
