# Numerical experiments for Sections 3.1 and 3.2

The manuscript already contains both plots. Running the experiments is optional.

## Reproducing the experiments

Use Python 3 and NumPy. The random initialization experiment also requires g++ or a compatible C++17 compiler with shared library support on Linux. Set the CXX environment variable to select the compiler. The tested configuration used NumPy 2.3.5 and g++ 14.2.0 on x86-64 Linux. From the extracted folder run

```sh
python ChenEwald-CAMC-experiments.py --figure wedge.tex
python ChenEwald-random.py --out reproduced --jobs 4
```

The first command checks the explicit construction, the two descent calculations and the two structured initializations, and writes the TikZ picture for Figure 1. The second reproduces the random trials, reruns the structured controls using the same diagnostic, and writes the result tables and the TikZ picture for Figure 2. Use --figure-only to regenerate just the illustrative random run. The manuscript replaces the TikZ color black with RevisionColor to mark revisions in red.

The second script compiles its embedded training loop in a temporary directory. It updates all 48 parameters by ordinary full-batch gradient descent, in double precision, with a zero derivative at a ReLU input of zero. Each update uses the full set of 1,536 points and the gradient of half the squared class-weighted cost. No run is filtered, reinitialized, or fitted to the labels in advance. Tiny differences across hardware or compilers may affect activation signs, particularly over long trajectories.

## Files

- results1600.csv contains one row per random initialization for 2,000 trials. Type I is gaussian and type II is small_bias.
- results16000.csv extends the first 100 parameter seeds of each type using identical data and initial parameters. These are continuations of the original trials. They are regenerated from step zero.
- controls.csv contains the 20 structured trials. A parameter seed of zero is a placeholder for deterministic initialization.
- summary.txt and structured.txt give the numerical output. The figure example was chosen to illustrate a clearly visible first-layer wedge and is included in the aggregate statistics.

## Interpreting the data

A wedge score for one class, layer, pair and step is the minimum of three counts, for coordinate signs (+,0), (0,+) and (+,+) after ReLU. The projected vertex (0,0) does not contribute. The main threshold is 26 of 512 per set. The four_sectors statistic also requires the vertex. These are occupancy tests. Earlier layers can have already compressed a cluster. The intact_wedge score restricts the test to classes with all preactivations strictly positive in every preceding layer at the same step. This condition holds automatically for the first layer. The intact_start_to_wedge score additionally requires strict positivity at step zero in all layers up to and including the one exhibiting the wedge.

- initial, during and final denote step 0, the maximum over steps 1 through the last step, and the last step. Scores are maximized over all eligible classes, layers and pairs unless a layer is specified. Individual counts in the table refer to trials, once per row.
- wedge_steps counts all steps after initialization at which at least one score reaches 26. These steps need not be consecutive. weak_wedge_steps uses threshold 1. A first or last step of -1 means that the threshold was never reached. For first_layer_class fields, -1 likewise denotes no qualifying layer.
- ever_wedged_classes counts distinct classes over the run. wedged_classes_during is the largest number simultaneously satisfying the criterion. peak_class and peak_layer are 1-based. Pair indices 1, 2 and 3 denote (1,2), (1,3) and (2,3). Ignore the peak location if the peak score is zero.
- cuts counts coordinates that are strictly positive on some samples and zero on others within a class and layer. max_origin and max_boundary are the largest numbers with all or at least one zero coordinate, respectively. matching and matched_wedge maximize the minimum origin count or wedge score over one-to-one assignments of the three classes to three layers. An origin count alone can reflect a cluster that was already collapsed at step zero.
- Each cost is the square root of the sum over classes of the within-class average squared prediction error. All runs use step size 0.01. Data seeds are repeated across independent parameter draws, so the frequencies describe these ten data sets and the specified choices of initialization.
