.. _api-firstorder-atomic:

*Generic*

***********************
Variables, Terms, Atoms
***********************

.. automodule:: logic1.firstorder.term

  Set of Variables
  ********************

  .. autoclass:: VariableSet
    :special-members:
    :exclude-members: __init__, __new__

    .. property:: stack
      :abstractmethod:

      The class internally keeps track of variables already used. This is
      relevant when creating unused variables via :meth:`Variable.fresh`. The
      :attr:`stack` can hold such internal states.

      .. seealso::
        * :meth:`.push` -- push information to :attr:`.stack` and reset
        * :meth:`.pop` -- restore information from :attr:`.stack`

    .. automethod:: __getitem__

    .. automethod:: get

    .. automethod:: imp

    .. method::
      pop() -> None
      push() -> None
      :abstractmethod:

      :meth:`.push` pushes the current status regarding used variables to a
      private stack and resets to the initial state where all variables are
      marked as unused. :meth:`.pop` recovers the status from the stack and
      thereby overwrites the current status.

      .. attention::
        :attr:`.stack`, :meth:`.push`, and :meth:`pop` are reserved for special
        situations.

        They allow to obtain variables from :meth:`Variable.fresh` within asychronous
        doctests in a reproducable way. In the following example,
        :meth:`.Formula.to_pnf` indirectly uses
        :meth:`Variable.fresh`:

        >>> from logic1.firstorder import *
        >>> from logic1.theories.RCF import *
        >>> x, a = VV.get('x', 'a')
        >>> f = And(x == 0, Ex(x, x == a))
        >>> f.to_pnf()
        Ex(G0001_x, And(x == 0, -G0001_x + a == 0))
        >>> f.to_pnf()
        Ex(G0002_x, And(x == 0, -G0002_x + a == 0))
        >>> VV.push()
        >>> x, a = VV.get('x', 'a')
        >>> g = And(x == 0, Ex(x, x == a))
        >>> g.to_pnf()
        Ex(G0001_x, And(x == 0, -G0001_x + a == 0))
        >>> VV.pop()
        >>> f.to_pnf()
        Ex(G0003_x, And(x == 0, -G0003_x + a == 0))

        Notice that we are not using any previously existing variables
        between ``VV.push()`` and ``VV.pop()`` above.

        See :file:`logic1/theories/RCF/test_pnf.txt` for a complete doctest
        file using this approach

  Terms
  *****

  .. autoclass:: Term
    :members: as_latex, sort_key, vars
    :exclude-members: __init__, __new__


  Variables
  *********

  .. autoclass:: Variable
    :members:
    :undoc-members:


.. automodule:: logic1.firstorder.atomic

  Atomic Formulas
  ***************

  .. autoclass:: AtomicFormula
    :members:
    :undoc-members:
    :exclude-members: atoms
    :special-members: __le__, __str__


  Generic Types
  *************

  We use type variables :data:`atomic.α <logic1.firstorder.atomic.α>`, :data:`.atomic.τ`,
  :data:`.atomic.χ`, and :data:`.atomic.σ` with the same names and definitions
  as in module :mod:`.formula`.

  .. data:: α
    :value: TypeVar('α', bound='AtomicFormula')
    :canonical: logic1.firstorder.term.α

    A type variable denoting a type of atomic formulas with upper bound
    :class:`logic1.firstorder.atomic.AtomicFormula`.

  .. data:: τ
    :value: TypeVar('τ', bound='Term')
    :canonical: logic1.firstorder.term.τ

    A type variable denoting a type of terms with upper bound
    :class:`logic1.firstorder.term.Term`.

  .. data:: χ
    :value: TypeVar('χ', bound='Variable')
    :canonical: logic1.firstorder.term.χ

    A type variable denoting a type of variables with upper bound
    :class:`logic1.firstorder.term.Variable`.

  .. data:: σ
    :value: TypeVar('σ')
    :canonical: logic1.firstorder.term.σ

    A type variable denoting a type that is admissible in addition to terms as a
    dictionary entry in :meth:`.AtomicFormula.subs`. Instances of type
    :data:`.σ` that are passed to :meth:`.AtomicFormula.subs` must not contain
    any variables. A typical example is setting :data:`σ` to :class:`int` in the
    theory of real closed fields.

  .. data:: κ
    :value: TypeVar('κ')
    :canonical: logic1.firstorder.term.κ

    A type variable denoting a sort key.
