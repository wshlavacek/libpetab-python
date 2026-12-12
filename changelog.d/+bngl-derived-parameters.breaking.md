BNGL parameters whose values are expressions of other parameters (e.g.,
`kb 2*kp`) are now algebraic entities, so they are no valid condition
targets or parameter table entries. BioNetGen computes their values again
when one of these parameters changes, e.g., by a condition after the start
of an experiment, which is how PEtab treats algebraic entities. Parameters
whose values are numbers or expressions of numbers remain constant. The
distinction is BioNetGen's own (`ConstantExpression` and `Constant` in its
XML)
