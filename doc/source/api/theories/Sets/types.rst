.. _api-Sets-types:

*Sets with Cardinality Constraints*

*****
Types
*****


.. automodule:: logic1.theories.Sets.types

    .. py:data:: Formula
       :type: typing.TypeAlias
       :value: firstorder.Formula[AtomicFormula, Variable, Variable, Never]

       Type alias for :class:`.firstorder.formula.Formula` in the theory of Sets.

    .. py:data:: Prefix
       :type: typing.TypeAlias
       :value: firstorder.Prefix[Variable]

       Type alias for :class:`.firstorder.quantified.Prefix` in the theory of Sets.
