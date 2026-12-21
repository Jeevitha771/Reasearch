"""Build and verify the final Phase 18 preview in a separate directory."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image

from . import phase18_convergence_review as convergence
from .build_manuscript import check, digest, encoded, file_bytes, read
from .build_phase18 import replace_once
from .phase18_convergence_plots import save
from .phase18_evidence import METHODS, SHARD, verify_hash
from .phase18_final_evidence import allocation_summary, audited_ap, covariance_audit
from .phase18_final_plots import allocation_plate, heldout_ap, validation_print
from .phase18_plots import PNG_DPI


PREVIOUS = convergence.OUTPUT
OUTPUT = Path("results/phase18-final")
REVISED_FIGURES = ("validation-paired-differences", "shot-allocation", "shot-allocation-aggregate", "heldout-ap")


ESTIMATOR = r"""\subsection{Fixed training objective}
Let $I$ be the number of clients and $J$ the number of trainable angles. Client $i$ has $n_i$ training examples and weight $p_i=n_i/\sum_{k=1}^I n_k$. At shared angle vector $\theta$, let $B=(B_1,\ldots,B_I)$ be the collection of uniform client batches, drawn without replacement. Define $b_i=|B_i|$ and $c_{ix}=p_i/b_i$ for $x\in B_i$. For the signed label $y_{ix}\in\{-1,1\}$, the loss is $\ell(f,y_{ix})=(f-y_{ix})^2/2$. Write $f_{ix}=f_\theta(x)$ for the Pauli expectation and $g_{ix}=\nabla_\theta f_{ix}$ for its gradient vector, with angles in radians. For $j=0,\ldots,J-1$ and $\sigma\in\{-1,+1\}$, $f_{ixj\sigma}$ is the expectation with angle $j$ shifted by $\sigma\pi/2$. Each trainable $R_Y$ occurs once, so $g_{ix,j}=(f_{ixj,+1}-f_{ixj,-1})/2$ \cite{schuld2019}.

Each example uses one training-forward estimate $\widehat f_{ix}$ based on $m_{ix}$ shots. Its residual $r_{ix}=\widehat f_{ix}-y_{ix}$ is shared across angles and used for both allocation and estimation. For cell $h=(i,x,j,\sigma)$, let $s_h=s_{ixj\sigma}$ be its production shot count and $\bar X_h=\bar X_{ixj\sigma}$ the mean of its fresh signed outcomes. The server's gradient estimate has components
\begin{equation}
 \widehat G_j=\sum_{i=1}^{I}\sum_{x\in B_i}\sum_{\sigma\in\{-1,+1\}}
                 \frac{\sigma c_{ix}r_{ix}}{2}\bar X_{ixj\sigma}.
 \label{eq:gradient}
\end{equation}
The server weights each client's within-batch mean by $p_i$ and takes one SGD step. Let $\mathcal F_0$ be the information available immediately before production. It includes $B$, $\theta$, the forward, proxy and pilot observations, and the selected schedule. The conditional mean of the gradient vector $\widehat G$ is $\sum_{i=1}^I\sum_{x\in B_i} c_{ix}r_{ix}g_{ix}$ because production has positive counts and uses fresh outcomes. Averaging the forward outcomes replaces $r_{ix}$ by $e_{ix}=f_{ix}-y_{ix}$. Averaging the uniform batches recovers the gradient of the training-size-weighted objective.

\subsection{Forward and production covariance}
At fixed $B$ and $\theta$, let $F_{ix}=\operatorname{Var}(\widehat f_{ix}\mid B,\theta)=(1-f_{ix}^2)/m_{ix}$. There are $H=2J\sum_{i=1}^I b_i$ production cells. The derivative covariance for example $x$ in $B_i$ at the realized count vector $s=(s_h)_{h=1}^H$ is diagonal.
\begin{align}
 [D_{ix}(s)]_{jj}
 &=\frac14\sum_{\sigma\in\{-1,+1\}}
                  \frac{1-f_{ixj\sigma}^{\,2}}{s_{ixj\sigma}},\\
 [D_{ix}(s)]_{jk}&=0 \quad (j\ne k).
\end{align}
The outcomes are independent across production cells given $\mathcal F_0$. Thus their conditional contribution to the gradient covariance is $\sum_{i=1}^I\sum_{x\in B_i}c_{ix}^2r_{ix}^2D_{ix}(s)$. Let $S$ be the random schedule before the forward, proxy and pilot draws. The law of total covariance and independent forward errors across batch examples give
\begin{equation}
\begin{aligned}
 &\operatorname{Cov}(\widehat G\mid B,\theta)\\
 &\quad=\sum_{i=1}^{I}\sum_{x\in B_i}c_{ix}^2
          \mathbb E[r_{ix}^{\,2}D_{ix}(S)\mid B,\theta]\\
 &\qquad+\sum_{i=1}^{I}\sum_{x\in B_i}c_{ix}^2
          F_{ix}g_{ix}g_{ix}^{\mathsf T}.
\end{aligned}
 \label{eq:totalcov}
\end{equation}
The first sum averages the conditional production covariance. The second is the covariance of the conditional mean and can have off-diagonal entries because the same residual multiplies each coordinate. With a deterministic schedule fixed before the forward draw, the expectation is $(e_{ix}^2+F_{ix})D_{ix}(s)$. The $F_{ix}D_{ix}(s)$ product remains. Adaptive counts and the residual can be dependent, so the expectation in \eqref{eq:totalcov} is joint. Loss is dimensionless on the Pauli expectation scale, and gradient covariance uses squared loss-gradient units. The guard addresses the conditional production covariance at a fixed batch and parameter state.

"""


def figure_block(text, label):
    pattern = (r"\\begin\{figure\*?\}\[[^]]+\](?:(?!\\end\{figure\*?\}).)*"
               r"\\label\{fig:" + label + r"\}\s*\\end\{figure\*?\}")
    blocks = re.findall(pattern, text, flags=re.S)
    check(len(blocks) == 1, f"missing or repeated figure label {label}")
    return blocks[0]


def caption(text, label, description):
    block = figure_block(text, label)
    new = re.sub(r"\\caption\{[^\n]*\}", lambda _: rf"\caption{{{description}}}", block)
    check(block != new, f"caption was not replaced: {label}")
    return replace_once(text, block, new)


def place_figures(text):
    # Queue the protocol and development figures early so they leave room for body text.
    pattern = r"\\begin\{(figure\*?)\}\[[^]]+\](?:(?!\\end\{figure\*?\}).)*\\end\{\1\}"
    blocks = [match.group() for match in re.finditer(pattern, text, re.S)]
    anchored = {figure_block(text, label) for label in ("allocation", "confusion")}
    early, plate = [], []
    for block in blocks:
        if block in anchored:
            plate.append(re.sub(r"^\\begin\{figure\*\}\[!t\]\n\\centering\n|\n\\end\{figure\*\}$", "", block))
        else:
            early.append(block)
    check(len(plate) == 2 and len(early) == 9, "incomplete figure placement")
    text = re.sub(pattern, "", text, flags=re.S)
    section = r"\section{Simulation Protocol}"
    text = replace_once(text, section, "\n\n".join(early) + "\n\n" + section)
    body = "\n\\par\\smallskip\n".join(plate)
    body = body.replace(r".485\textwidth", r".47\textwidth")
    body = body.replace(r"width=\textwidth]{figures/heldout-ap", r"width=.94\textwidth]{figures/heldout-ap")
    body = body.replace(r"width=\textwidth]{figures/holdout-confusion",
                        r"width=.91\textwidth]{figures/holdout-confusion")
    section = r"\section{Limitations, Ethics, and Availability}"
    text = replace_once(text, section, "\\FinalResultsPlate{\n" + body + "\n}\n\n" + section)
    return replace_once(text, r"\bibliography{generated/references}",
                        "\\IEEEtriggeratref{4}\n" + r"\label{page:refs}\bibliography{generated/references}")


def manuscript(text):
    first, last = map(text.index, (r"\subsection{Fixed training objective}", r"\section{Conditional Guard}"))
    text = text[:first] + ESTIMATOR + text[last:]
    text = replace_once(text, r"\input{generated/evidence.tex}", r"""\input{generated/evidence.tex}
\renewcommand{\dbltopfraction}{0.95}
\renewcommand{\textfraction}{0.06}
\setcounter{dbltopnumber}{2}
\setlength{\dbltextfloatsep}{13pt plus 3pt minus 2pt}
\setlength{\dblfloatsep}{12pt plus 2pt minus 2pt}
\makeatletter
\newcommand{\FinalResultsPlate}[1]{\twocolumn[{\centering\def\@captype{figure}#1\par}]}
\makeatother""")
    text = replace_once(text, "on a small held-out malignant validation draw", "on a small malignant draw from the development proxy pool")
    text = replace_once(text, r"Then the conditional variance along $a$ is $\sum_h w_h/s_h$ with $w_h=a_j^2K_h(1-f_h^2)$.",
                        r"Let $f_h=f_{ixj\sigma}$. Conditional on $\mathcal F_0$, the production variance along $a$ is "
                        r"$\sum_{h=1}^H w_h/s_h$, with $w_h=a_j^2K_h(1-f_h^2)$.")
    text = replace_once(text, r"For $H$ cells, two-sided", "Two-sided")
    text = text.replace(r"\sum_h\max", r"\sum_{h=1}^H\max").replace(r"\sum_h v_h", r"\sum_{h=1}^H v_h")
    text = text.replace(r"\sum_h\frac{1}{s_h}", r"\sum_{h=1}^H\frac{1}{s_h}")
    text = replace_once(text, "The box event covers the selected feasible schedule even though the pilot also drives its selection.",
                        "On the simultaneous coverage event, the bound holds for the schedule selected from the pilot data.")
    text = caption(text, "flow",
                   "WDBC pipeline from the fixed cohort split to final scoring. Training-forward, proxy, pilot "
                   "and production draws use separate streams. Production outcomes are fresh conditional on "
                   "the assigned counts. The server broadcasts the updated parameters for the next round.")
    text = caption(text, "hospitals",
                   r"Training class counts by simulated hospital for the locked WDBC cohort. The Dirichlet "
                   r"partition used concentration \Skew{} and seed \HoldoutSplit{} for the cohort split and hospital partition.")
    text = caption(text, "validation-paired",
                   "Development validation contrasts after each number of completed updates, including "
                   "initialization. Curves give mean guarded-minus-baseline differences in percentage points "
                   "and ribbons give the observed range across three paired splits. All panels in a row share "
                   "a scale. Dashed lines mark zero.")
    text = caption(text, "common",
                   r"Exact conditional production variance along the estimated direction. Points are means "
                   r"of paired guarded-minus-reference differences within each development seed. The dashed "
                   r"line marks zero. Increases are differences above the audit cutoff among \DefinedPairs{} "
                   r"defined draws per reference. The horizontal scale is in thousandths of squared gradient units.")
    text = caption(text, "measurements",
                   "Measured training shots per round across the 900 locked checkpoints. Each method used "
                   "2,000 shots per round. Hatching marks the proxy and pilot measurements charged and "
                   "discarded by matched uniform.")
    text = replace_once(text, figure_block(text, "allocation"), r"""\begin{figure*}[!t]
\centering
\begin{minipage}[b]{.485\textwidth}
  \centering
  \includegraphics[width=\linewidth]{figures/shot-allocation.pdf}\\[-1pt]
  \small (a) Seed 101, first round
\end{minipage}\hfill
\begin{minipage}[b]{.485\textwidth}
  \centering
  \includegraphics[width=\linewidth]{figures/shot-allocation-aggregate.pdf}\\[-1pt]
  \small (b) Mean across the locked panel
\end{minipage}
\caption{Production shots per hospital and angle, summed over examples in the round batch and over both shifts. Panel (a) uses the same seed and round for all methods. Panel (b) averages 300 logged rounds per method, covering \TrainRounds{} rounds for each of \TestSeeds{} training seeds. Both panels share the same color scale.}
\label{fig:allocation}
\end{figure*}""")
    text = replace_once(text, "show the recorded budget and one paired example of the per-client allocation.",
                        "show the recorded budget, a paired allocation snapshot, and the mean shot allocation "
                        "across the locked panel.")
    text = replace_once(text, r"\APEffect{} points.", r"\APEffect{} percentage points.")
    text = text.replace(r"\APBootHigh]$ points.", r"\APBootHigh]$ percentage points.")

    original_ap = figure_block(text, "holdout")
    original_confusion = figure_block(text, "confusion")
    text = replace_once(text, original_ap + "\n\n", "")
    text = replace_once(text, original_confusion, r"""\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/heldout-ap.pdf}
\caption{Locked holdout average precision (AP) differences in percentage points for Guarded relative to each uniform baseline. Points show the \TestSeeds{} paired training seeds. The summary panel shows mean differences and exploratory 95\% percentile bootstrap intervals over whole seed pairs on the same cohort. Dashed lines mark zero.}
\label{fig:holdout}
\par\medskip
\includegraphics[width=\textwidth]{figures/holdout-confusion.pdf}
\caption{Confusion matrices on the same \TestRows{} locked cases across \TestSeeds{} trained seeds per method. A score of \ScoreThreshold{} or higher predicts malignant. Each cell shows the percentage within the true class and the mean count per training seed in parentheses.}
\label{fig:confusion}
\end{figure*}""")
    return place_figures(text)


def build(output):
    check(not output.exists(), f"use a fresh output directory: {output}")
    convergence.verify(PREVIOUS)
    previous = read(PREVIOUS / "provenance.json")
    data = read(PREVIOUS / "figure-data.json")
    contrasts = read(PREVIOUS / "paired-contrasts.json")
    aggregate = allocation_summary(data)
    ap = audited_ap(PREVIOUS)
    equation = covariance_audit()
    pairs = data["allocation"]["shots"]
    snapshot = {method: pairs[method] for method in METHODS}
    mean = {method: aggregate["methods"][method]["mean_by_hospital_parameter"] for method in METHODS}
    check(aggregate["checkpoints"] == 900 and all(
        row["checkpoints"] == 300 for row in aggregate["methods"].values()
    ) and all(sum(row.values()) == 2000 for row in data["budget"].values())
          and data["validation"]["validation_size"] == 60
          and data["allocation"]["seed"] == 101 and data["allocation"]["round_index"] == 0,
          "a hard-coded figure caption count disagrees with the receipts")
    vmin = min(float(np.min(a)) for a in (*snapshot.values(), *mean.values()))
    vmax = max(float(np.max(a)) for a in (*snapshot.values(), *mean.values()))
    aggregate["plotted_common_scale"] = [vmin, vmax]
    output.mkdir(parents=True)
    replaced = {f"figures/{name}.{ext}" for name in REVISED_FIGURES for ext in ("pdf", "png")}
    for name in previous["output_sha256"]:
        if name in ("preview.tex", "generated/common-states.png", "generated/heldout-ap.png") or name in replaced:
            continue
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file_bytes(PREVIOUS / name))
    (output / "preview.tex").write_bytes(manuscript(file_bytes(PREVIOUS / "preview.tex").decode()).encode())
    figures = output / "figures"
    save(validation_print(contrasts), figures, REVISED_FIGURES[0])
    save(allocation_plate(snapshot, vmin, vmax, aggregate=False), figures, REVISED_FIGURES[1])
    save(allocation_plate(mean, vmin, vmax, aggregate=True), figures, REVISED_FIGURES[2])
    save(heldout_ap(ap), figures, REVISED_FIGURES[3])
    (output / "allocation-summary.json").write_bytes(encoded(aggregate))
    evidence = {
        "equation_4": equation, "ap_plot": ap,
        "verified_phase18_numerical_macros": True, "verified_phase18_table_cells": True,
        "data_source": str(SHARD / "training-seal.json"), "test_evaluations_performed": 0,
    }
    (output / "final-audit.json").write_bytes(encoded(evidence))
    tracked = [PREVIOUS / "preview.pdf", PREVIOUS / "provenance.json", Path(__file__).resolve(),
               Path(__file__).with_name("phase18_final_evidence.py").resolve(),
               Path(__file__).with_name("phase18_final_plots.py").resolve()]
    hashes = {path.relative_to(output).as_posix(): digest(file_bytes(path))
              for path in output.rglob("*") if path.is_file()}
    provenance = {
        "phase": 18, "revision": "final preview", "png_dpi": PNG_DPI,
        "inputs": {path.resolve().relative_to(Path.cwd()).as_posix(): digest(file_bytes(path)) for path in tracked},
        "output_sha256": hashes, "revised_figures": REVISED_FIGURES,
    }
    (output / "provenance.json").write_bytes(encoded(provenance))
    print(f"Reconciled {aggregate['checkpoints']} sealed rounds and verified Eq. (4); wrote {output}")


def verify(output):
    manifest = read(output / "provenance.json")
    convergence.verify(PREVIOUS)
    for path, checksum in manifest["inputs"].items():
        verify_hash(Path(path), checksum)
    for path, checksum in manifest["output_sha256"].items():
        verify_hash(output / path, checksum)
    check(file_bytes(output / "preview.pdf").startswith(b"%PDF-"), "missing compiled preview")
    log = (output / "preview.log").read_text(encoding="utf-8", errors="replace")
    check(not re.search(r"Overfull|too (?:large|tall)|(?:Citation|Reference).*undefined|"
                        r"undefined (?:citations|references)", log, re.I),
          "overflow or unresolved references in the final preview")
    names = re.findall(r"<use (figures/[^>]+\.pdf)>", log)
    check(len(names) == len(set(names)) == 13, "unexpected count of compiled figure plates")
    for name in names:
        relative = Path(name)
        vector = file_bytes(output / relative)
        check(vector.startswith(b"%PDF-") and not re.search(rb"/Subtype\s*/Image\b", vector),
              f"missing or rasterized plate {name}")
        with Image.open(output / relative.with_suffix(".png")) as png:
            png.verify()
            check(png.width >= 2000 and all(abs(dpi-PNG_DPI) < .1 for dpi in png.info["dpi"]),
                  f"invalid PNG resolution for {name}")
    keys = re.findall(r"\\bibitem\s*(?:\[[^}]+\])?\{([^}]+)\}",
                      (output / "preview.bbl").read_text(encoding="utf-8"))
    check(sorted(keys) == read(output / "evidence.json")["source_review"]["cited_keys"], "bibliography differs")
    aux = (output / "preview.aux").read_text(encoding="utf-8")
    labels = dict((name, (number, page)) for name, number, page in
                  re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}\}", aux))
    tex = (output / "preview.tex").read_text(encoding="utf-8")
    references = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    check(references.issubset(labels), f"missing compiled cross-reference: {references-labels.keys()}")
    check(labels.get("eq:totalcov", (None,))[0] == "4", "covariance equation numbering changed")
    check(labels.get("fig:confusion", (None,))[0] == "12", "confusion figure numbering changed")
    check(int(labels["fig:holdout"][1]) == int(labels["fig:confusion"][1]) < int(labels["page:refs"][1]),
          "held-out AP and confusion figures must appear together before the bibliography")
    print(f"Verified {len(names)} vector/PNG plates, {len(keys)} references, and all preserved previews")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (build if args.command == "build" else verify)(args.output)


if __name__ == "__main__":
    main()
