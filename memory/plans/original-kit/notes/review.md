# Decisions to check with your supervisor

The immediate output is a prototype and a test of a research hypothesis. The final paper depends on the measured results. The supplied educational project and Gemini report are useful inputs, but neither is required in the implementation folder. Do not send a licensed paper or identifiable private data to an external service.

| Issue in the proposed plan | Choice in this kit |
|---|---|
| The draft executes forward measurements twice and deducts them once. Its scale adds a forward variance term to an already noisy squared residual. | Measure once per training example and condition on this realized residual for allocation. Validate the unconditional covariance separately. |
| Counts such as 159 and 59 cannot split equally between two signs. | One integer variable per signed, per-example circuit. Count unequal shifts correctly. |
| Scalar Pauli expectations and probability-scale losses have different derivatives. | Use +/-1 expectation targets throughout training. Use probability-like scores only for metrics. |
| The draft assumes all angles will affect the measured qubit. | Numerically and structurally test the readout. Change the ansatz if necessary. |
| Substituting a single number per hospital ignores batch scaling and projection. | Start with one sampled patient per site. Keep example indices and batch factors in the general formulas. |
| The draft assumes strict feasibility, guaranteed improvement and no difference in guarantees for smaller uncertainty sets. | Test feasible reference, overlap, flat objectives, rounding and budgeted uncertainty separately. |
| An equal-production comparison can obscure overhead. | Use practical uniform and practical trace controls as well. Include all actual training calls in the ledger. |
| Precise timings, recent citations and usefulness for diagnosis remain unverified. | Measure CPU costs and audit primary sources. Report uncertainty, negative results and the difference between a minority class and a truly rare class. |

The initial layout, seeds, label convention and 2,000-shot breakdown are reproducible design choices. They can be changed in a separately recorded experiment. Keep the original pilot results. A three-seed WDBC pilot is exploratory. An improvement in measurement variance alone cannot establish a clinical benefit.
