New validation task `CheckBnglReferences` for problems with BNGL models: a
species that the mapping table names has to be a seed species, named exactly
as BioNetGen names it (with a hint if the name writes the same species in
another way, e.g., with another order of components or molecules, other bond
labels, or another compartment notation). Observable and noise formulas, and
the values for their placeholders in the measurement table, must not refer to
species, so that data are compared to BNGL observables and functions only.
Compartments of BNGL models are no condition targets, because BioNetGen
cannot change the size of a compartment. All of this can be checked from
BioNetGen's XML, without network generation
