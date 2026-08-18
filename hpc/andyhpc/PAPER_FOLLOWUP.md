# Two-model DP-AggZO paper follow-up

The completed first group used RoBERTa/MNLI `K=64, epsilon=2, C=5,
LR=8e-5` and OPT-1.3B/SQuAD `K=16, epsilon=2, C=7.5, LR=1e-5`.

Submit the follow-up with:

```bash
hpc/andyhpc/submit_paper_k256_k64.sh
```

This uses the explicit commands published in the official artifact README:

- RoBERTa/MNLI: `K=256, epsilon=6, C=2.5, LR=1e-4`, seed 42.
- OPT-1.3B/SQuAD: `K=64, epsilon=2, C=2, LR=6e-5`, seed 0.

The RoBERTa run enables the paper-style local test split. Its K=256/epsilon=6
target is 78.2% test accuracy; the OPT target is 78.3% test F1. The paper also
reports a K=256/epsilon=2 MNLI result, but does not disclose the winning
learning-rate/clipping-threshold tuple, so this launcher does not invent one.

Both models run concurrently in one two-GPU allocation. Before `sbatch`, the
submitter copies the complete dirty checkout, including Git metadata, into
`OUTPUT_ROOT/source_snapshot`. The queued job runs only from that private
snapshot and verifies every Python, shell, and YAML hash against
`submission_manifest.json`.

Both arms write exact clipping diagnostics. Their complete output is
analysis-only and is not a public DP-safe artifact.

Validate scheduler acceptance without creating a run directory:

```bash
hpc/andyhpc/submit_paper_k256_k64.sh --test-only
```
