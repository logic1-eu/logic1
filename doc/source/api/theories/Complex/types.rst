.. _api-Complex-types:

*Complex*

*****
Types
*****


.. automodule:: logic1.theories.Complex.types

    .. py:data:: α
       :value: TypeVar('α')

       Generic type variable.

    .. py:data:: η
       :value: TypeVar('η', bound='AST')

       Type variable for :class:`~logic1.theories.Complex.ast.AST` nodes.

    .. py:data:: τ
       :value: TypeVar('τ', bound='Term')

       Type variable for instances of :class:`~logic1.theories.Complex.term.Term`.

    .. py:data:: RationalNumber
       :type: typing.TypeAlias
       :value: int | float | fractions.Fraction | gmpy2.mpq

       Type alias for rational number types.

    .. py:data:: Number
       :type: typing.TypeAlias
       :value: RationalNumber | complex

       Type alias for :data:`RationalNumber` and :class:`complex`.

    .. py:data:: Formula
       :type: typing.TypeAlias
       :value: firstorder.Formula[AtomicFormula, Term, Variable, Number]

       Type alias for :class:`.firstorder.formula.Formula` in the theory of complex numbers.
