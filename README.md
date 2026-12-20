# The Abstract Universe

## 1. Foundational Axioms

- **A1 (Observer):** An observer capable of observing and reasoning exists.
- **A2 (Complete ToE):** A complete Theory of Everything exists.
  "Complete" is taken strictly: it accounts for all observations of the observer and descends to a foundation where nothing remains unexplained.
  Under A2, there is nothing "outside" this theory.

## 2. Deduction

- **A1 (Observer)** establishes the starting point: an observer capable of observing and reasoning, together with everything she can observe and reason about.
- **A2 (Complete Theory of Everything)** demands strict completeness: nothing remains unexplained, and nothing exists outside the scope of the theory.
  Consequently, no structure at the fundamental base can be assumed to have unexplained intrinsic properties, relations, distinctions, rules or ontology.
  Crucially, even A1's axiomatic status belongs exclusively to the *theory* (the observer's descriptive language), not to the base itself.
- **Section 2** draws the consequences of A1 + A2: all structure, matter, spacetime, geometry, physical laws, mathematics, information, meaning and every formalism, including the axioms themselves, must be emergent and belong to the observer's descriptive language.
  None of these categories can be attributed intrinsically to the base.

## 3. Emergence

### Emergence of unary

One route by which structure can emerge is a split:

$$
U\longrightarrow (A,B)
$$

This is a construction, not a deduction from A1 and A2: it shows that such a description exists.

Here, $U,A,B$ are symbols in the observer's descriptive language. They do not assert intrinsic properties of the base.

The observer can describe both resulting parts in exactly the same way as the whole.

For example, using its own mathematics:

$$
0=0+0
$$

or, using infinite cardinal arithmetic:

$$
\kappa=\kappa+\kappa.
$$

Neither expression characterizes the base. Both illustrate the same idea: a description can remain unchanged under decomposition.

This produces unary objects: objects with no distinguishable states. Their multiplicity is the observer's count, not a property of the base.

### Emergence of Binary

A further decomposition introduces nested relations:

$$
\begin{aligned}
U&\longrightarrow(A,B),\\
A&\longrightarrow(A_1,A_2).
\end{aligned}
$$

Now the observer can distinguish parts by their relational positions:

$$
A_1\subset A,\qquad B\not\subset A.
$$

No intrinsic properties are necessary. The distinction arises entirely from the constructed relations.

Repeated decomposition produces a binary tree.

Its paths can be represented by finite binary strings:

$$
s\in\{0,1\}^{*}.
$$

The branch labels are arbitrary: swapping 0 and 1 gives a different string but the same relational structure. Their significance arises from the observer's interpretation.

A structure capable of representing binary information has emerged.

### Emergence of Mathematics and Computation

Once binary representations and their interpretation are available, standard mathematical constructions allow the emergence of arithmetic, computation and universal computation.

$$
\text{Binary strings} \longrightarrow \text{Numbers} \longrightarrow \text{Arithmetic} \longrightarrow \text{Computation} \longrightarrow \text{Turing machines}.
$$

Mathematics and information are therefore not assumed at the foundation. They are properties of emergent observers.

The **A2** axiom can now be stated:

$$
\boxed{ \text{An emergent observer describes its entire structure, including its own emergence down to the fundamental base where nothing remains to be explained} }
$$


## 4. Typicality and Measurements

**A1** shows that observers exist, and the construction above shows one way they can emerge. Neither says which observer-containing structures are typical. For that we need a measure, and counting provides it: take a finite set of bits and arrange it in every possible way. Each arrangement that describes the observer is a description of her, and the shortest descriptions dominate the count, however the observer is defined. 

Compression allows minimal descriptions, so observer should expect to find herself in compressed structure. 

This weighting is the proposal developed below and tested in the papers and simulations.


### Core principle

The universe is static and timeless. Nothing is executed and nothing arrives from outside.
Time is not a parameter of this universe. It is an ordering the observer finds among the arrangements that describe her.

An **observer** is an equivalence class: all the arrangements of information that describe her. Relabeling 0 and 1, for instance, changes the arrangement but not the observer.

> Among all arrangements, read by the spectral compression code (made precise below), the weight of an observer is the sum over every arrangement that yields her,
> each counted as $2^{-\mathrm{length}}$.

### The trinity: G – ψ – D

| | Layer | Role |
|---|---|---|
| $\psi$ | Wavefunction | Spectral compression codec of the nature |
| $D$ | Discrete data | Samples of $\psi$ drawn by the Born rule, dithered like pixels rendered from a smooth signal |
| $G$ | Geometry | What the samples look like from inside, within which space, QM, GR, objects and the observer emerge |

Geometry is not a background in which $\psi$ evolves. It is what $D$ looks like from inside.

We observe that the universe waves according to complex-valued spectral wavefunction.  
A wavefunction costs its spectral description length $\mathcal{C}_{\mathrm{spec}}(\psi)$.
The samples are drawn by the Born rule, here taken as independent:

$$
P(D \mid \psi) = \prod_{x \in D} |\psi(x)|^2
$$

The data cost is $\mathcal{C}_D = -\log_2 P(D \mid \psi)$, so the total length of a description is

$$
\ell(\psi, D) = \mathcal{C}_{\mathrm{spec}}(\psi) + \mathcal{C}_D = \mathcal{C}_{\mathrm{spec}}(\psi) - \log_2 P(D \mid \psi)
$$

and the weight of an observer $O$, a set of geometries that count as her, is

$$
W(O) = \sum_{\psi} 2^{-\mathcal{C}_{\mathrm{spec}}(\psi)} \sum_{D \,:\, G(D) \in O} P(D \mid \psi)
$$

Since $2^{-\ell(\psi,D)} = 2^{-\mathcal{C}_{\mathrm{spec}}(\psi)}\,P(D \mid \psi)$, this is the core principle written out: every arrangement counted as $2^{-\mathrm{length}}$.

$$
W(O) = \sum_{(\psi, D) \,:\, G(D) \in O} 2^{-\ell(\psi, D)}
$$

The probability that she finds herself in a particular history $\gamma \in O$ is

$$
\mathbb{P}(\gamma \mid O) = \frac{1}{Z_O} \exp\left(-\mathcal{C}_O[\gamma]\right), \qquad Z_O = W(O)
$$

where

$$
\mathcal{C}_O[\gamma] = -\ln \sum_{\psi} 2^{-\mathcal{C}_{\mathrm{spec}}(\psi)} \sum_{D \,:\, G(D) = \gamma} P(D \mid \psi)
$$

The predictable physics emerges:

$$
\text{law (short } \psi\text{)} \;\Rightarrow\; \text{predictable } D \;\Rightarrow\; \text{small } \mathcal{C}_D \;\Rightarrow\; \text{large } \mathbb{P}(\gamma\mid O)
$$

Sudden jumps would need many high-frequency modes, which exponentially suppresses their measure. Inertia emerges as the smoothest, cheapest walk.


## Contents

- **[The Visualized Theory](gallery.md)** — Gallery of simulations showing emergent gravity, inertia, and atomic structures.
- **[Papers & HTML Versions](https://juhameskanen.github.io/abstract/)** — Compiled papers (HTML + PDF).
- **[Project Wiki](https://github.com/juhameskanen/abstract/wiki)** — Research notes and discussions.
- **[Spectral Complexity](https://pypi.org/project/wavefunction)** — Complex-valued wavefunction class for **Spectral Complexity** measure.
- **[CHANGELOG](CHANGELOG.md)** — Project history.
- **[LICENSE](LICENSE.md)** — License information.



## License & Disclaimer

Usage for academic study and non-commercial research is permitted with proper citation.

**Disclaimer**
THE THEORY IS PROVIDED "AS IS". Use at your own risk of ontological crisis or wavefunction collapse.

---
©Copyright 1988 ... 2026 - The Abstract Universe Project. All rights reserved.

[![Build and Upload PDFs](https://github.com/juhameskanen/abstract/actions/workflows/build-pdf.yml/badge.svg)](https://github.com/juhameskanen/abstract/actions/workflows/build-pdf.yml) – Builds and uploads the latest PDF versions of the papers

[![Build and Deploy HTML (GitHub Pages)](https://github.com/juhameskanen/abstract/actions/workflows/build-pages.yml/badge.svg)](https://github.com/juhameskanen/abstract/actions/workflows/build-pages.yml) – Generates and deploys HTML versions of papers to GitHub Pages
