This is a project-specific variant of
[QuadMatrix](https://github.com/m-vokhm/QuadMatrix).

It contains additional client-delegate integration.

The `ClientDelegate` interface, located in the
`com.mvohm.quadmatrix.api` package, is a project-facing callback
interface intended for passing messages from the library to a client
application.

If this library is ever decoupled from the project which still requires this
functionality, the interface can be easily extracted
into a standalone API module or included into the project.

#### Version 1.1.0

Includes all the changes of [QuadMatrix 1.2.3](https://github.com/m-vokhm/QuadMatrix/releases/tag/v1.2.3)
(see [CHANGES.md](CHANGES.md)): parallel computations, faster and more accurate iterative refinement,
the fixes of the accurate solutions, Quadruple 1.7.1. The client delegate works as before, but the operations
performed in parallel report their progress from several threads (the calls of the delegate are synchronized);
`Matrix.setParallelismThreshold(Integer.MAX_VALUE)` makes all the computations run in the calling thread.

#### Version 1.0.0

Includes all the changes of [QuadMatrix 1.1.1](https://github.com/m-vokhm/QuadMatrix/releases/tag/v1.1.1)
(see [CHANGES.md](CHANGES.md)): Quadruple 1.7.0, support for `QuadValue`, faster multiplication,
stricter checks of the arguments. The client delegate works as before; the progress of the multiplication
of `DoubleMatrix` is counted with the new algorithm (5 operations per element of each row of the factor).
