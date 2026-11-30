.. _api-RCF-types:

*Real Closed Fields*

*****
Types
*****


.. automodule:: logic1.theories.RCF.types

    .. py:data:: Formula
       :type: typing.TypeAlias
       :value: firstorder.Formula[AtomicFormula, Term, Variable, Number]

       Type alias for :class:`.firstorder.formula.Formula` in the theory of Real Closed Fields.

    .. py:data:: Number
       :canonical: logic1.theories.RCF.flint.types.Number
       :type: typing.TypeAlias
       :value: int | float | fractions.Fraction | gmpy2.mpq

       Type alias for rational number types.

    .. py:data:: Prefix
       :type: typing.TypeAlias
       :value: firstorder.Prefix[Variable]

       Type alias for :class:`.firstorder.quantified.Prefix` in the theory of Real Closed Fields.
