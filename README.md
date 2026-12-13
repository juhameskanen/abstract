# The Abstract Universe

## Core principle

The universe is static and timeless. Nothing is executed and nothing arrives from outside. An **observer** is an equivalence class: all the arrangements of information that describe her.

> Among all arrangements, read by the spectral code, the weight of an observer is the sum over every arrangement that yields her, each counted as $2^{-\mathrm{length}}$.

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


