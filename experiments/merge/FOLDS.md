# Are the requests disjoint?

Post-hoc check after the first model results. It preserves every observation,
including failed fidelity checks, in the original setting. Use
partitions.py --source with the pinned tokenizers and datasets to reconstruct
the exact input selections. The --record flag recreates partitions.csv.
The default command does not read weights, images or text. It checks that
the ordered source IDs recorded in the measurement logs agree with the
reconstructed selections. It checks the hashes for overlap offline.

* Count 154 distinct input recipes for 14 programs. A recipe fixes a
  sampling rule, model, source length and batch size. It can serve multiple
  PRs, interventions, prompt lengths or suffix lengths. Each recipe has
  three folds of six requests (or batches). Compare fold zero to the union
  of the confirmation folds and compare the two confirmation folds.
* Compare multimember batches **both** by component window and in full.
  Hash the token ID list in order for each text window. This covers the
  original input before relabeling, sorting, copying rows or generating
  tokens. For Imagenette hash original encoded image bytes. This does not
  test for similar downsampled images. For DDPM check explicit generator
  seeds per batch. Do not equate a different seed with a test on a distinct
  real example. The audit checks input selection and log correspondence.
  It cannot verify every byte transferred to the GPU from a digest of
  source IDs.
* The 154 recipes use 94 Multi-News, 45 GovReport, three QMSum, ten
  Imagenette and two DDPM selections. No within-setting overlaps of source
  documents, images or seeds between folds. No duplicate source windows in a
  recipe. This does **not** make inputs across settings or PRs independent.
  Control arms intentionally use the same input. The 200 QMSum samples
  have 35 distinct meeting contexts. The check in LONG.md requires
  distinct source texts in addition to IDs and token prefixes.
* In 40 GovReport recipes distinct windows can come from the same document
  within a fold. Join any two batches that share a source document and count
  connected components. In 21 recipes both confirmation folds have only
  one component each. The bootstrap resamples six observed batches within a
  process. It describes sensitivity to these requests, without establishing
  a confidence guarantee over new documents. For #2752 independently repeat
  the model panel using disjoint sets of Qasper papers (PIVOT.md). Keep the
  original evidence and denominators.
* The audit excludes synthetic grids, trace archives, and tensor-level
  perturbations as separate inputs. The Qasper extension performs its own
  token digest and per-paper partition checks. No raw text, images or token
  sequences are redistributed.
