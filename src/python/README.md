# Python package `vfc`

Heuristic possibilistic clustering on fuzzy tolerance relations: the D-AFC family of
algorithms of D. A. Viattchenin. The package follows the .NET library of this repository
(`src/dotnet`) and reproduces its results; it needs Python 3.10 or later and NumPy.

The modules:

| Module | Contents |
|---|---|
| `vfc.tolerance` | fuzzy tolerance from attribute data, accuracy threshold, levels, the leap heuristic |
| `vfc.closure` | max-min transitive closure, transitive opening |
| `vfc.taga` | transitive approximation by six aggregation operators |
| `vfc.relational` | D-AFC(c), D-PAFC, D-AFC(u) |
| `vfc.prototype` | D-AFC-TC, D-AFC-TC(α), D-PAFC-TC, the TAGA and TO variants, H-AFC-TC, H-AFC-TAGA |
| `vfc.intuitionistic` | intuitionistic fuzzy data and tolerances; D-PAIFC, D-AIFC(c), D-PAIFC-TC, the order-free definition |
| `vfc.supervision` | D-AFC-PS(c), D-AIFC-PS(c), partially supervised fuzzy c-means, classification by typical points |
| `vfc.uncertain` | interval-valued, fuzzy-number, three-way and asymmetric data; stability and stable structure of interval data |
| `vfc.applications` | attribute reduction, large data through interval-valued representatives, group preference relations |
| `vfc.inference` | membership functions, fuzzy inference systems, rules from an allotment, JSON and `.fis` files |
| `vfc.validation` | V_LMF, V_QMF, V_MSC; purity, Rand, adjusted Rand, NMI, Fowlkes–Mallows; potential numbers of clusters; choice of the largest cluster size |
| `vfc.io` | reading attribute data and tolerance matrices |
| `vfc.cli` | the command-line tool `vfc` |

## Installation

From the repository root:

```
python -m pip install -e src/python
```

## Usage

```python
import vfc

data = vfc.io.load_data("datasets/sneath_sokal.csv")
tolerance = vfc.build_tolerance(data.values, distance="squared-euclidean", normalization="max")

principal = vfc.dpafc(tolerance).best  # the number of clusters is found
print(principal.alpha, principal.centers, principal.sizes, principal.score)

ranking = vfc.dafc(tolerance, clusters=2)  # a given number of clusters
for allotment in ranking[:3]:
    print(allotment.alpha, allotment.centers, allotment.score)
print(vfc.allotment_measures(ranking[0]))
```

The algorithms that work on a transitive closure, approximation or opening take the same
tolerance; the normalised attribute data are optional and only break ties between typical
points:

```python
normalized = vfc.normalize(data.values, "max")
by_leap = vfc.dafc_tc(tolerance, data=normalized).best  # level chosen by the leap heuristic
hierarchy = vfc.hafc_tc(tolerance, data=normalized)  # one allotment per level
approximation = vfc.transitive_approximation(tolerance, "mean")
```

A rule base is generated from an allotment and the data it was built from; the file it is
saved to is read by the .NET tool as well, and the other way round:

```python
from vfc import inference

system = inference.extract_rules(principal, data.values, feature_names=data.feature_names)
print(system.evaluate([3.0, 3.0]).outputs)
inference.save_json(system, "rules.json")
```

Objects and clusters are numbered from zero. An algorithm returns a `Ranking`: the
allotments of one class of solutions, best first, with the statistics of the search in
`ranking.stats`. An empty ranking means that no allotment exists.

A fuzzy tolerance is a plain square NumPy array; a relation given directly is read with
`vfc.io.load_tolerance` or passed as an array.

## Command line

The package installs the command `vfc` (also `python -m vfc`). It has the commands and the
options of the tool `mfuzzy` of the .NET library, which the README of the repository
describes, and prints the same tables, JSON and CSV:

```
vfc cluster --algorithm dpafc --input datasets/sneath_sokal.csv --distance squared-euclidean --normalize max
vfc cluster --algorithm dafc --clusters 3 --input datasets/iris.csv --format json --output iris.json
vfc cluster --algorithm dafc-tc --input datasets/sneath_sokal.csv --rules rules.json
vfc infer --system rules.json --input 3,3
vfc size --input datasets/sneath_sokal.csv
vfc matrix build --input datasets/iris.csv
```

`vfc --help` lists the commands, `vfc <command> --help` the options of one. The exit code is
0 on success, 1 when the command line cannot be parsed, 2 for wrong parameters or data and 3 when no allotment exists. Files are
written in UTF-8 without a byte-order mark. The number of search nodes reported by the two
tools differs, because the searches prune differently; the allotments do not.

## Speed

The combination search is single-threaded Python, while the .NET library searches with
vector instructions on all cores. Small and medium data are fine: D-AFC(3) on the Iris data
takes about ten seconds. Runs that relax the separation of the clusters many times over on
a few hundred objects (D-AFC(3) on the Seeds, Wine and Penguins data) take hours; use the
.NET library for those.

## Tests

```
python -m pip install -e "src/python[dev]"
python -m pytest src/python
```

`tests/test_reproduction.py` recomputes the runs archived in `results/reproduction` and
compares the allotments, the values of the criterion, the validity measures and the external
indices with the archive.
