# Extending SIDT Classes
The default SIDT classes are designed for predicting scalar or boolean targets. However, some molecular properties are more complex objects that really shouldn't be handled as a simple vector. In these cases one can extend the relevant SIDT class using inheritance and overriding primarily only the `choose_extension`, `fit_tree` and sometimes `evaluate` functions. In the examples we have done this for surface diffusion rate coefficients. 

#Surface Diffusion Example

In this example we are interested in predicting the Arrhenius parameters for fcc-hcp site diffusion for a given adsorbate on a surface. Arrhenius parameters parameterize the rate coefficient as $k(T) = A T^n e^{-E_a/RT}$ with parameters $A$, $n$ and $E_a$ where $T$ is the temperature in K and $R$ is the gas constant. These parameters are generally fit together making them correlated and making it inadvisable to attempt to estimate them independently. Since this is a reaction rate coefficient associated with particular reaction sites this is a single evaluation case and we are interested in subclassing `SubgraphIsomorphicDecisionTree`

So our subclass will start with 
```
class SurfaceDiffusionEstimator(SubgraphIsomorphicDecisionTree):
```

Next need modify how we choose extensions. Usually 1000 K is about the middle of the target temperature range so we handle this by evaluating $\ln(k(1000 K))$ and using that in place of the scalar for each `Datum`:
```
def choose_extension(self, node, exts):
        """
        select best extension among the set of extensions
        returns a Node object
        almost always subclassed
        """
        Tref = 1000.0
        minval = np.inf
        minext = None
        for ext in exts:
            new,comp = split_mols(node.items, ext)
            val = np.std([np.log(x.value.get_rate_coefficient(T=Tref)) for x in new])*len(new) + np.std([np.log(x.value.get_rate_coefficient(T=Tref)) for x in comp])*len(comp)
            if val < minval:
                minval = val 
                minext = ext 
        
        return minext
```

Then we need to modify how we fit our rules. For rate coefficients that vary $e^{-E_a/RT}$ it makes more sense to use a geometric average of $k(T)$ (which corresponds to a normal average of energies). Fortunately this is possible to do analytically in this case which makes it easy to write a function that does so: 
```
def average_kinetics(items):
    Aunits = items[0].value.A.units
    
    if Aunits in {'cm^3/(mol*s)', 'cm^3/(molecule*s)', 'm^3/(molecule*s)'}:
        Aunits = 'm^3/(mol*s)'
    elif Aunits in {'cm^6/(mol^2*s)', 'cm^6/(molecule^2*s)', 'm^6/(molecule^2*s)'}:
        Aunits = 'm^6/(mol^2*s)'
    elif Aunits in {'s^-1', 'm^3/(mol*s)', 'm^6/(mol^2*s)'}:
        # they were already in SI
        pass
    elif Aunits in {'m^2/(mol*s)', 'cm^2/(mol*s)', 'm^2/(molecule*s)', 'cm^2/(molecule*s)'}:
        # surface: bimolecular (Langmuir-Hinshelwood)
        Aunits = 'm^2/(mol*s)'
    elif Aunits in {'m^5/(mol^2*s)', 'cm^5/(mol^2*s)', 'm^5/(molecule^2*s)', 'cm^5/(molecule^2*s)'}:
        # surface: dissociative adsorption
        Aunits = 'm^5/(mol^2*s)'
    elif Aunits == '':
        # surface: sticking coefficient
        pass
    else:
        raise ValueError(f'Invalid units {Aunits} for averaging kinetics.')
    
    A = np.exp(sum(np.log(d.value.A.value_si) for d in items)/len(items))
    n = sum(d.value.n.value_si for d in items)/len(items)
    Ea = sum(d.value.Ea.value_si for d in items)/len(items)
    return SurfaceArrhenius(A=(A,Aunits), n=n, Ea=(Ea,"J/mol"))
```
We can then override `fit_tree` to use this averaging and do uncertainties for this averaging scheme: 
```
def fit_tree(self, data=None):
   """
   fit rule for each node
   """
   Tref = 1000.0
   fmax = 1.0e5
   if data:
       self.clear_data()
       self.root.items = data[:]
       self.descend_training_from_top(only_specific_match=False)
        
   for node in self.nodes.values():
       if len(node.items) == 0:
           node.rule = None
           continue
                
       node.rule = Rule(value=average_kinetics(node.items))
            
       data_mean = np.mean(np.log([k.value.get_rate_coefficient(Tref) for k in node.items]))
       node.rule.num_data = len(node.items)
            
       if node.rule.num_data == 1:
           node.rule.uncertainty = RateUncertainty(mu=0.0, var=(np.log(fmax) / 2.0) ** 2, N=1, Tref=Tref, data_mean=data_mean, correlation=node.name)
           node.rule.comment = f"Only one reaction rate"
       else:
           dlnks = np.array([
                    np.log(average_kinetics([node.items[k] for k in list(set(range(len(node.items)))-{i})]).get_rate_coefficient(Tref) / 
                          node.items[i].value.get_rate_coefficient(Tref)) for i in range(len(node.items))
                ])
           mu = np.mean(dlnks)
           s = np.std(dlnks)
           node.rule.uncertainty = RateUncertainty(mu=mu, var=s ** 2, N=node.rule.num_data, Tref=Tref, data_mean=data_mean, correlation=node.name)
                
   for node in self.nodes.values():
       if node.rule is not None:
           continue
       n = node
       while n.rule is None:
           n = n.parent
       node.rule = n.rule
```
With those two overrides our `SurfaceDiffusionEstimator` is now usable. In the Jupyter Notebook example we do modify `evaluate` to use the uncertainties to help better pick nodes to evaluate from. However, that was not a necessary override for the rate coefficient target. 