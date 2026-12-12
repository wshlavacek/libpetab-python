New validation task `CheckBnglSpecies` for problems with BNGL models: a
species that the mapping table names has to be a seed species, named exactly
as BioNetGen names it (with a hint if the name differs only in the order of
components or molecules, the place of the `$`, or the compartment
notation), and observable and noise formulas must not refer to species, so
that data are compared to BNGL observables and functions only. Both can be
checked from BioNetGen's XML, without network generation
