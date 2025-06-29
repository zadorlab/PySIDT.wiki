# Decompositions

SIDTs fundamentally learn by iteratively expanding more general substructure representations into more and more specific substructure representations to generate a decision tree. For substructure properties that will involve tagged substructures in the training data (ex: reaction rate coefficients, micro-pKas, bond lengths) this does not require any particular nuance as the SIDT can simply expand around those tagged substructures. However, for properties of whole structures (ex: enthalpy of formation, stability classification, co-adsorbed association energy) we need to decompose them into chemically useful sets of tagged substructures SIDT. This is somewhat analogous to molecular fingerprint generation and message passing processes in deep neural network contexts. By default in the `MultiEvalSubgraphIsomorphicDecisionTreeRegressor` the contributions from the SIDT prediction on each decomposition structure are summed and those of `MultiEvalSubgraphIsomorphicDecisionTreeBinaryClassifier` are or-reduced (if any substructure evaluates True it evaluates True, otherwise evaluates False). 

At simplest one might decompose by tagging every atom or every bond. In the former case if we used `atom_decomposition_noH` (which tags all heavy (non-hydrogen) atoms) from `pysidt.decompositions` to decompose CH2O we would get the structures: 
```
1 * C u0 p0 c0 {2,D} {3,S} {4,S}
2 O u0 p2 c0 {1,D}
3 H u0 p0 c0 {1,S}
4 H u0 p0 c0 {1,S}
```
and 
```
1 C u0 p0 c0 {2,D} {3,S} {4,S}
2 * O u0 p2 c0 {1,D}
3 H u0 p0 c0 {1,S}
4 H u0 p0 c0 {1,S}
```

The simple decompositions: `atom_decomposition`,`atom_decomposition_noH`, and `bond_decomposition` can handle many common cases. However, when important interactions involved with the property are not fully localized or when the decomposition might be generating a lot of structures that are not useful to resolving the particular property. For co-adsorbed lateral interactions on surfaces in the past we have used a decomposition that tags every pair of atoms that are bonded to a site. It is worth noting, that your decomposition structures do not all have to have the same number or identity of tags. For example if one were interested in computing the enthalpy of formation of cyclic molecules, where ring strain is a concern, one can both do the heavy atom decomposition and decompose the rings such that for C1CC1 you might get:
```
1 * C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}
2 * C u0 p0 c0 {1,S} {3,S} {6,S} {7,S}
3 * C u0 p0 c0 {1,S} {2,S} {8,S} {9,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {1,S}
6 H u0 p0 c0 {2,S}
7 H u0 p0 c0 {2,S}
8 H u0 p0 c0 {3,S}
9 H u0 p0 c0 {3,S}
```
and 3 copies (due to symmetry) of 
```
1 * C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}
2 C u0 p0 c0 {1,S} {3,S} {6,S} {7,S}
3 C u0 p0 c0 {1,S} {2,S} {8,S} {9,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {1,S}
6 H u0 p0 c0 {2,S}
7 H u0 p0 c0 {2,S}
8 H u0 p0 c0 {3,S}
9 H u0 p0 c0 {3,S}
```
as long as the root group/s properly accommodate all decomposition structures.
