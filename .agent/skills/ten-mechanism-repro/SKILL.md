---
name: ten-mechanism-repro
description: Verify and reproduce research mechanisms in a host implementation. Use when pinning paper or author-code references, checking mechanism behavior on the real execution path, or deciding whether an experiment version meets a project's acceptance criteria.
---

# Research mechanism reproduction

## Establish the scope

Read the task and the project's authoritative acceptance records. Identify the target mechanism, implementation tree, approved operations, training and evaluation protocol, and the evidence required for acceptance. A read-only review uses the sources and records allowed by the task. Implementation, experiments and publication require their own authorization.

Keep source identity, project thresholds, approved exceptions and progress in project records. For the repository hosting this skill, consult [the source manifest](../../../reprodce_data/SOURCES.md), [the experiment report](../../../results/research/issue354/REPORT_354.md) and [the run records](../../../results/research/issue354/V1_PROTOCOL_RUNS.md) as needed. Resolve conflicts against the user's current instructions and evidence for the exact experiment version.

## Verify the reference behavior

| Available reference | Verification |
|---|---|
| Author code corresponding to the target paper | Pin the paper version, repository commit and relevant functions. Compare the author reference and host implementation with matched inputs, parameters and upstream gradients as applicable. Compare the behavior affected by the mechanism, including intermediate values, discrete choices and gradient destinations when relevant. |
| Paper only, or no matching runnable author code | Pin the paper version and cite the equations, algorithm steps or stated invariants. Use hand-computable cases or an independent small reference to establish expected outputs. For qualitative requirements, vary the input that should change the mechanism's behavior and verify the expected direction or invariant. Record unspecified choices as assumptions and test consequential assumptions independently. |

For each essential behavior, record the source location, implementation location, fixture, expected result and observed result. Set numerical tolerances before comparing. Document any adaptation needed by the host architecture, identify the behavior it must preserve, and verify that behavior at the integration point. Keep uncertain findings explicit.

## Verify the actual execution path

Trace the production training entry point to the verified mechanism. Check the active configuration and affected outputs, losses, gradients or updates as applicable. If the project exports outputs from a saved checkpoint, reload that checkpoint and verify the export path and its output identity. Tie evidence to the implementation version and experiment artifacts. A unit test and a score each establish only the behavior they directly measure.

## Evaluate and decide

1. Before formal training, verify reference alignment and activation in the real execution path. When a fix needs a controlled comparison, hold inputs, order, initialization and optimization conditions fixed where applicable, and isolate one mechanism difference.
2. Apply the project's existing admission checks to the actual exported artifact. If a check fails, report the failed criterion and the earliest supported divergence. Reuse comparable evidence for the same version.
3. Evaluate the admitted artifact under the declared frozen protocol. Verify artifact identity, protocol identity and effective settings; record the measured value and apply the project's threshold.
4. Report reference alignment, actual-path activation, admission and evaluation separately. Mark reproduction successful only when the required evidence exists for the same experiment version. Preserve qualifying historical versions and honor explicit project-level acceptance decisions. Distinguish confirmed failures from missing evidence.

Project-specific scripts can help locate records or compare results. Check what a script actually validates before adopting its verdict.
