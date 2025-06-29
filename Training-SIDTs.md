# Decompositions (Multi-Evaluation SIDTs)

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

# Root Group/s
In all cases we need to define an initial tagged substructure representation or initial tagged substructure representations that we can expand the tree from with the keyword `root_group`. In multi-evaluation cases this is directly related to the decomposition function so if we were to use a heavy atom decomposition a good root group in the [RMG adjacency list](https://reactionmechanismgenerator.github.io/RMG-Py/reference/molecule/adjlist.html) format for a non-radical training set might be: 
```
1 * R!H u0 px cx
```
where R!H denotes an atom that is not a hydrogen atom, u0 denotes that the atom has no unpaired electrons and px and cx indicate that nothing is specified about the number of electron pairs or charge. 

There is one hard and fast rule about these root groups which is that every tagged structure (whether directly from the training data or through a decomposition) must be subgraph isomorphic to one of the root groups. 

In the surface diffusion rate coefficient example where data looks like: 
```
1    C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}
2    H u0 p0 c0 {1,S}
3    H u0 p0 c0 {1,S}
4    H u0 p0 c0 {1,S}
5 *1 O u0 p2 c0 {1,S} {6,S}
6 *2 X u0 p0 c0 {5,S}
7 *3 X u0 p0 c0
```
we used a root group of 
```
1 *1 R u0 px cx {2,[S,D,T,Q]}
2 *2 X u0 p0 c0 {1,[S,D,T,Q]}
3 *3 X u0 p0 c0
```

Especially with very small datasets where a little bit of qualitative chemical knowledge can make a significant difference or when doing transfer learning one may be interested in starting the SIDT generation with an initial tree that is more than just the root groups. Starting with additional nodes in the tree will not cause any trouble for PySIDT's algorithms. In particular, we provide the `initial_root_splits` keyword that allows you to easily define an initial set of groups that go in the nodes immediately under the root node (in the case when there is only one root group) and the `nodes` attribute which can be used to initialize the SIDT from a list of `Node` objects corresponding to an initial tree either loaded from a file or constructed manually. 

# Generating SIDTs
## Running Training
Broadly the SIDT constructors need supplied with the `root_group` parameter, if multi-evaluation the function for the decomposition, what values the parameters for each atom/bond can take on (element,bond orders,unpaired electrons,site types,site morphologies) and a few other parameters. In particular, `n_strucs_min` assigns the minimum number of disconnected structures that can be within a substructure (Group) in the tree, (which may be relevant if you have a disconnected root group/s) and `max_nodes` tells it how many nodes to generate (before any postpruning processes). 

`SubgraphIsomorphicDecisionTree`-based example:
```
sidt = SurfaceDiffusionEstimator(root_group=root,
            r=[ATOMTYPES[x] for x in ["X","H","C","O","N"]], 
            r_bonds=[1,2,3,1.5,4,0.0],
            r_un=[0])
sidt.generate_tree(data=training_data)
sidt.regularize(data=train, check_data=True)
```

`MultiEvalSubgraphIsomorphicDecisionTreeRegressor` example: 
```
sidt = MultiEvalSubgraphIsomorphicDecisionTreeRegressor(
    atom_decomposition_noH,
    root_group=root,
    r=[ATOMTYPES[x] for x in ["C", "O"]],
    r_bonds=[1, 2, 3, 1.5],
    r_un=[0],
    fract_nodes_expand_per_iter=0.1,
)
sidt.generate_tree(data=train, max_nodes=120, validation_set=val, scale_uncertainties=True)
sidt.regularize(data=train, check_data=True)
```

`MultiEvalSubgraphIsomorphicDecisionTreeBinaryClassifier` example: 
```
sidt = MultiEvalSubgraphIsomorphicDecisionTreeBinaryClassifier(
                                               atom_decomposition_noH,
                                               root_group=root,
                                               r=[ATOMTYPES[x] for x in ["C","O"]],
                                               r_bonds=[1,2,3],
                                               r_un=[0,1],
                                               r_site=[], 
                                              )


sidt.generate_tree(data=data,max_nodes=100)
sidt.trim_tree()
sidt.regularize()
```

## Speeding Training Up
There are four parameters that primarily affect how fast SIDT training occurs. The first two: `iter_max` and `iter_item_cap` are focused on the deeper and fairly complex extension generation algorithm. We generally recommend keeping these at the default values of `iter_max=2` and `iter_item_cap=100` see <a href="https://doi.org/10.1039/D3RE00684K">Johnson and Green 2024</a> for more details on the extension generation algorithm and these parameters. 

The other two focus on the subsampling algorithm developed in <a href="https://doi.org/10.26434/chemrxiv-2024-vbh8g">Johnson et al. 2025</a>. In general, extension generation at a particular node is speed limited by how fast we can compare possible extensions with the set of training structures at that node. So nodes with the most training structures tend to take the longest. The subsampling algorithm speeds up extension generation by feeding the extension generation algorithm subsamples of the training structures rather than all of the training structures. In general, the `max_structures_to_generate_extensions` parameter sets the number of subsamples the algorithm will draw from the full set of training structures (when the number of training structures is greater than `max_structures_to_generate_extensions`). However, before reducing that value we recommend first setting `choose_extension_based_on_subsamples=True`, which causes the subsampling algorithm to be used in extension selection (as well as extension generation). 

## Saving SIDTs
Generated SIDTs can be written to a .json file by calling `write_nodes(sidt,file)`. 