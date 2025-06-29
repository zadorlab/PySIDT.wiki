# Loading SIDTs
In general, one should load the nodes for an SIDT from a .json file with `read_nodes` and use those nodes to initialize the SIDT. In many cases this is very simple and straightforward, however, in some cases it may be inconvenient to have the rules at each node stored as json-serializable objects. In these cases the objects are automatically recursively decomposed into dictionary forms and can be loaded by providing a `class_dict` keyword that is a dictionary mapping the class name of each needed object to a constructor for that object. In the surface diffusion rate coefficient example this looks like: 
```
nodes = read_nodes(file, class_dict={"SurfaceArrhenius": SurfaceArrhenius, "RateUncertainty": RateUncertainty, "ScalarQuantity":ScalarQuantity})
sidt = SurfaceDiffusionEstimator(nodes=nodes)
```

# Evaluating SIDTs
Once the SIDT is loaded one can evaluate on specific `Molecule` objects by calling `sidt.evaluate` on them. Both the `SubgraphIsomorphicDecisionTree` and `MultiEvalSubgraphIsomorphicDecisionTreeRegressor` have `trace` and `estimate_uncertainty` options that provide the node or list of nodes that training structures were evaluated at and the estimated prediction uncertainty. While `MultiEvalSubgraphIsomorphicDecisionTreeRegressor` has `return_decomp` which causes it to return the decomposition structures and their individual corresponding (True/False) evaluation. 
For the `MultiEvalSubgraphIsomorphicDecisionTreeRegressor` this will look something like
```
val,unc = sidt.evaluate(mol, estimate_uncertainty=True)
```