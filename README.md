# DeiT-Small image classification pipeline

DIMER pipeline for **DeiT-Small** (`facebook/deit-small-patch16-224`), a data-efficient Vision Transformer trained on ImageNet-1k. The pipeline loads the checkpoint only from a digest-verified local snapshot, returns top-k softmax scores over the ImageNet-1k classes, and adds a bounded fine-tuning workflow that replaces the head for a new set of classes, compares it with majority-class and zero-shot baselines, and exports a SafeTensors adapter.

> **The upstream snapshot is pinned** to Hub commit `164deee347853469b97442b3817f22eece80c7e3` (pinned 2026-09-25). The manifest records every file's byte size and SHA-256, and each LFS digest matched the Hub's record. A Kaggle T4 default-path run on 2026-09-26 completed only after a manual restart (not a one-pass `Run all`); the 2026-10-04 review-fix revision `31c8179` ran in one pass with no restart on a fresh Colab Tesla T4 (Colab CLI, 16/16 code cells, 0 errors); the blob `6d45ab558ea6` ran its default path in one pass on a fresh Colab T4 on 2026-10-24, the tier C blob `c9f866b04ad5` on 2026-10-25, and blob `6880a987dcb7` (prose-mismatch revision, PR #4 head `78b00d0`) on 2026-10-25; the blob `12c76cbf` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (DAT20 refusal display) passed its default path and a scripted DAT20 refusal on a hosted Colab T4 on 2026-10-29; REL12 BYOD exercise and REL2 browser Run all pending (see [Release status](#release-status)).

## Upstream alignment

- Model: `facebook/deit-small-patch16-224`
- Revision: `164deee347853469b97442b3817f22eece80c7e3`
- Upstream weight license: Apache-2.0
- Upstream task: single-label classification over the 1000 ImageNet-1k classes
- Repository adaptation: bounded gradient fine-tuning of a new head, with the whole network trained by default or the transformer frozen
- Executed artifact: `pytorch_model.bin`, read once with `torch.load(..., weights_only=True)` (the Hub repository has no SafeTensors file) and converted to `model.converted.safetensors` (SHA-256 pinned), which is served through a strict `ViTForImageClassification.from_pretrained` load that maps the checkpoint's transformers 4.x tensor names onto the 5.x modules; `tf_model.h5` is recorded for provenance, never staged
- Preprocessing: DeiT's own evaluation transform (bicubic resize to 256 px, centre crop 224, ImageNet mean/std), not the snapshot's `preprocessor_config.json` (224 px resize, mean/std 0.5)
- Tutorial sample: `Cleanlab/cifar-10-subset` at commit `bb5a7aabf1d14d2d1e3e49d0d8f917bda3622f75` (MIT), `frog` and `truck` folders

## Quick start

```python
from PIL import Image
from deit_classification_pipeline import (
    SAMPLE_CLASSES, DeiTPipeline, assign_duplicate_groups, fetch_sample_archive, majority_class,
    read_class_archive, split_dataset,
)

pipe = DeiTPipeline.from_pretrained(allow_download=True)   # stages + verifies weights/deit-small-patch16-224
print(pipe.predict(Image.open("photo.jpg"), top_k=5)["predictions"][0]["top_k"])

info = fetch_sample_archive("data", allow_download=True)             # pinned archive, SHA-256 checked
records = read_class_archive(info["path"], classes=SAMPLE_CLASSES)
records, _summary = assign_duplicate_groups(records)                # copies of one photograph share a group
train, held_out = split_dataset(records, train_fraction=0.7, group_key="group")
adapter = DeiTPipeline.from_pretrained(class_names=SAMPLE_CLASSES)
adapter.finetune(train)                                               # 5 epochs, whole network
print(adapter.evaluate(held_out, majority=majority_class(train)))     # accuracy, balanced accuracy, baseline
adapter.save_artifact("outputs/deit_adapter.safetensors")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`, and run `pytest` for the offline test suite. No weights or dataset are needed: `tests/test_small_model.py` builds a two-layer `ViTForImageClassification` with random weights on 32 px inputs, and the data tests build their own small archives.

## Pinning the snapshot

The snapshot is pinned (see [Upstream alignment](#upstream-alignment)). To move to a newer upstream commit, from the repository root with network access to huggingface.co:

1. Run `python tools/pin_snapshot.py` (or `--revision <commit>`). It resolves `main` to a commit, downloads the four manifest files at that commit into `weights/deit-small-patch16-224/`, checks each LFS file against the Hub's SHA-256, records the LFS SHA-256 of `tf_model.h5` without downloading it, and writes the commit and digests into the manifest and `MODEL_REVISION`.
2. Commit, then run `python tools/build_notebook.py` and commit the regenerated notebook.
3. Update the commit and digests cited in `README.md`, `MODEL_CARD.md`, `STATUS.md`, `docs/WEIGHTS.md`, `tutorials/README.md` and `docs/release-verification.md`.
4. Run `python tools/validate_release_assets.py` and `pytest`. A new pin invalidates any recorded execution, so the status returns to Candidate until the new commit is run.

## Weights layout

```
weights/deit-small-patch16-224/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files + 1 reference file)
  preprocessor_config.json   # committed; 224 px resize, mean/std 0.5 (recorded, not used)
  config.json                # staged; ViTForImageClassification, 384 wide, 12 layers, 6 heads, patch 16
  pytorch_model.bin          # git-ignored, 88,283,631 bytes; the pickle source, read once to convert
  model.converted.safetensors   # git-ignored, 88,225,584 bytes; the served file (SHA-256 aad9d62d6a6a…)
  README.md                  # staged with the weights
```

## Input ceilings and decision rule

`MIN_IMAGE_SIDE = 8`, `MAX_IMAGE_SIDE = 4096`, `MAX_BATCH = 64`, `NUM_IMAGENET_CLASSES = 1000`, `DEFAULT_TOP_K = 5`. The reported label is the softmax argmax; there is no threshold and no reject option. Adaptation datasets hold up to 5,000 records over 2 to 1,000 classes, with at least 2 images per class. See `MODEL_CARD.md` for what the score means and who owns an abstention rule.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/deit-classification-pipeline/blob/main/tutorials/deit_classification_colab.ipynb)

`tutorials/deit_classification_colab.ipynb` is declared `E2E` / `GUIDED` under DIMER Notebook Specification 2.5 and is **standalone** (§4); since 2026-10-04 the tutorial builds its own isolated `uv` Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt` and runs every later cell there, so nothing is installed into the kernel and `Run all` needs no restart (**Linux x86_64 runtimes only**): `tools/build_notebook.py` generates it, and it carries the package modules, the model identity, the manifest and the runtime pins, so it runs without this repository. Its default `Run all` path downloads and verifies the pinned CIFAR-10 subset, groups its 200 duplicate and darkened pairs so that no photograph lands on both sides of the split, measures the majority-class and zero-shot ImageNet baselines, probes a blank and a noise image, fine-tunes, evaluates the held-out split with counts and 95% Wilson intervals (zero-shot is already at ceiling on frog versus truck, and the notebook says so), classifies an unseen split, and exports and reloads the adapter. BYOD image and dataset branches are off by default. See `tutorials/README.md` and `docs/release-verification.md`.

## Release status

**Candidate.** The current blob `74bc0966` (`7e12f2b` on branch `deps/transformers-5.20.2`, not merged; transformers 5.20.2, with the model loaded from the pinned conversion through a strict `ViTForImageClassification.from_pretrained`, see `docs/WEIGHTS.md`) passed its default path on a hosted Colab Tesla T4 on 2026-12-09 (16/16 code cells, exit 0, 0 errors, one pass, no restart; Colab CLI `colab exec -f`, not a browser `Run all`), and every printed metric line equals the 2026-11-07 transformers 4.57.6 run of `84271ab0`; its scripted DAT20 refusal was not re-run for this blob. Blob `0bbfeed6` (`main` at `1b10c07`, the filelock 4.3.3 lock bump of PR #10) has no hosted run recorded. REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate recorded in `docs/release-verification.md`.

History (REL14, 2026-11-07, transformers 4.57.6): the blob `84271ab0` (`main` at `2857028`, after the pillow 13 lock-header update; the current blob until the transformers 5.20.2 move, history now) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-07; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-07; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `deit_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `e0893875` and `12c76cbf`, were history for it (REL14). It differs from `e0893875` only in lock-header text (`git diff f94ec89 2857028 -- tutorials/deit_classification_colab.ipynb`): the header of `requirements-colab.lock.txt` and its copy in the install cell now name pillow 13.0.0 instead of 11.3.0, so the install cell's `LOCK_SHA256` changed, and the generator revision stamps moved from `3ebf9d91b7a9` to `234ed1d26b36`; no locked pin changed. REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stayed open for that blob, as does every other open gate recorded in `docs/release-verification.md`.

History (REL14): the blob `e0893875` (`main` at `f94ec89`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `deit_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `12c76cbf`, were history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stayed open for that blob, as does every other open gate recorded in `docs/release-verification.md`.

The blob `12c76cbf` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `627fdc3`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (`USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `deit_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).

**History (earlier blobs; REL14).** The snapshot is pinned (`164deee`). The default-path execution recorded on 2026-09-26 (Kaggle T4, exact notebook blob `1a0317f0db42`, commit `4386e6d`, both BYOD branches off) needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence. On its seeded split of 60 held-out CIFAR-10 thumbnails, accuracy was 1.000 for the fine-tuned head and 0.983 for the zero-shot ImageNet mapping (majority baseline 0.500, untrained head 0.483), a one-image difference; unseen accuracy 1.000; one runtime. That split was not duplicate-aware: 25 of 60 held-out and 19 of 60 unseen images had a pixel-identical copy in train (46 and 36 a copy of either kind). The 2026-10-04 review-fix revision (uv isolated environment, duplicate-aware split, guided layer) ran in one pass with no restart on a fresh Colab Tesla T4 through the Colab CLI on 2026-10-04 (blob `af76a2d0e80f`, 16/16 code cells, 0 errors; zero-shot 59/60, fine-tuned 60/60 on the new split: zero-shot is at ceiling, so no fine-tuning gain is measurable, the same counts as the local CPU check). The blob `6d45ab558ea6` (commit `6c57d9f`, regenerated so the model is served from the pinned safetensors conversion) completed its default path in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-24 (Colab CLI, 16/16 code cells, 130.3 s; zero-shot 59/60, fine-tuned 60/60, again at ceiling; adapter reload equivalent); the tier C blob `c9f866b04ad5` (`5433a05`) completed its default path in one pass on 2026-10-25 (152.5 s); blob `6880a987dcb7` (PR #4 head `78b00d0`, prose-mismatch revision) completed its default path in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 16/16 code cells, 112.3 s; zero-shot 59/60, fine-tuned 60/60; adapter reload equivalent); earlier blobs' runs, including `6d45ab558ea6`, are history (REL14). The then-current historical-wording blob `da256e5e` (commit `9d2483b`) ran its default path in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 16/16 code cells, 111.7 s; zero-shot 59/60, fine-tuned 60/60, at ceiling). REL12 BYOD exercise and REL2 browser Run all pending before promotion: release step 7 has not been run. Static checks, unit tests and the small-model test do not constitute notebook execution evidence; `docs/release-verification.md` defines the release gate.

## Documentation

- `MODEL_CARD.md`: MODEL_CARD_SPEC 1.2 card, provenance, input/output contract.
- `docs/WEIGHTS.md`: weight and sample-data provenance, pinning and hosting notes.
- `STATUS.md`: release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are Apache-2.0, and the tutorial's sample archive is MIT; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
