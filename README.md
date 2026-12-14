# The Abstract Universe

## The Axioms

1. An observer capable of observing and reasoning exists.
2. A complete Theory of Everything exists, describing all observations.

Two premises, zero predefined physical or mathematical foundations.

## The Fundamental Base

We make no assumptions about the fundamental base. In particular, we assume no:

- Finiteness or infinitude.
- Mathematical or informational structure.
- Distinctions, relations or properties.
- Laws, rules or preferred configurations.
- Space, time, fields or external agents.

Even calling it *nothing*, *zero* or *infinity* is an interpretation, not a statement of intrinsic properties. 
These are mathematical descriptions available to the observer, not properties of the base.

The base has no words of its own, not even "information". Zero and infinity are the closest descriptions available to an observer, 
because both are unchanged by division (zero divided yields zero, infinity divided yields infinity). 
This invariance is what makes emergence possible. There is no substrate: dividing an abstract zero or infinity yields nothing but more of the same.

### Emergence of unary

The observer attempts to describe the fundamental base using its own mathematical language.

The simplest conceivable construction is a split:

$$
U\longrightarrow (A,B) 
$$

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

This produces unary objects: multiple objects with no distinguishable states.

## Emergence of binary

A further decomposition introduces nested relations:

$$
\begin{aligned} U&\longrightarrow(A,B),\\\ A&\longrightarrow(A_1,A_2). \end{aligned}
$$

Now the observer can distinguish parts by their relational positions:

$$
A_1\subset A,\qquad B\not\subset A.
$$

No intrinsic properties are necessary. The distinction arises entirely from the constructed relations.

Repeated decomposition produces a binary tree.

Its paths can be represented by finite binary strings:

$$
s\in\\{0,1\\}^{\*}.
$$

The branch labels are arbitrary. Their significance arises from the observer's interpretation.

Binary information has emerged.

## Emergence of mathematics and computation

Once binary distinctions are available, standard mathematical constructions provide:

$$
\text{Binary strings} \longrightarrow \text{Numbers} \longrightarrow \text{Arithmetic} \longrightarrow \text{Computation} \longrightarrow \text{Turing machines}.
$$

Mathematics and information are therefore not assumed at the foundation. They are properties of emergent observers.


## The theory of everything

The original question can now be stated:

$$
\boxed{ \text{Can an emergent observer describe its entire structure, including its own emergence from the fundamental base?} }
$$

The theory must explain not only the structures we observe, but also the emergence of the observer, information, mathematics and the physical laws themselves.

This is not a metaphysical claim. A metaphysical position assumes something outside the theory, and a theory with assumptions left outside is incomplete. 
A theory that aims at completeness cannot leave any such assumptions outside itself.

## Core principle

The universe is static and timeless. Nothing is executed and nothing arrives from outside. 
An **observer** is an equivalence class: all the arrangements of information that describe her.

> Among all arrangements, read by the spectral code, the weight of an observer is the sum over every arrangement that yields her,
> each counted as $2^{-\mathrm{length}}$.

## The trinity: G – ψ – D

| | Layer | Role |
|---|---|---|
| $\psi$ | Wavefunction | Spectrally compressed description |
| $D$ | Discrete data | Dithered samples of $\psi$ (Born rule) |
| $G$ | Geometry | What the samples look like from inside: space, objects, the observer |

## The math

A wavefunction costs its spectral description length $\mathcal{C}_{\mathrm{spec}}(\psi)$. The samples are drawn by the Born rule, here taken as independent:

$$
P(D \mid \psi) = \prod_{x \in D} |\psi(x)|^2
$$

The total length of a description is therefore

$$
\ell(\psi, D) = \mathcal{C}_{\mathrm{spec}}(\psi) - \log_2 P(D \mid \psi)
$$

and the weight of an observer $O$, a set of geometries that count as her, is

$$
W(O) = \sum_{\psi} 2^{-\mathcal{C}_{\mathrm{spec}}(\psi)} \sum_{D \,:\, G(D) \in O} P(D \mid \psi)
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
©Copyright 2001 ... 2026 - The Abstract Universe Project. All rights reserved.

[![Build and Upload PDFs](https://github.com/juhameskanen/abstract/actions/workflows/build-pdf.yml/badge.svg)](https://github.com/juhameskanen/abstract/actions/workflows/build-pdf.yml) – Builds and uploads the latest PDF versions of the papers

[![Build and Deploy HTML (GitHub Pages)](https://github.com/juhameskanen/abstract/actions/workflows/build-pages.yml/badge.svg)](https://github.com/juhameskanen/abstract/actions/workflows/build-pages.yml) – Generates and deploys HTML versions of papers to GitHub Pages


