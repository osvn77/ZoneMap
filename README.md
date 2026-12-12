# Mapping intraprostatic recurrence after focal therapy: test-time-adapted multimodal language modeling

A treated zone can shrink between surveillance scans. A recurrent focus near its edge may therefore lie inside the original outline and outside the current one. This project studies how often that distinction changes the location assigned to a recurrence.

**The unit of analysis is a prostate sector at one visit.** Each scan contributes twelve sectors across the apex, mid gland and base. The model combines multiparametric MRI with treatment history and prior clinical findings. It estimates recurrence probability and assigns a side of the treatment boundary. An uncertain sector near the boundary can remain indeterminate.

## From the three-month scan to the next visit

| At the three-month reference | At a surveillance visit | At pathology review |
| --- | --- | --- |
| Establish the initial treatment outline. | Propagate the outline into the current scan and update the visit model without outcome labels. | Compare sector findings with mapped biopsy cores or whole-mount pathology. |

The imaging analysis tracks detection and location separately. Sector AUROC measures discrimination. Balanced accuracy gives equal weight to in-field and out-of-field recurrence. Confidence intervals resample participants so that visits from the same person stay together.

## Working with a surveillance series

Run the commands from the project root with Python 3.14. Keep clinical records and study outputs outside the source tree.

```sh
cd code
python -m pip install -r requirements.txt
python -m moving_zone inspect DATA
```

`DATA` is the directory containing an anonymized `index.csv` and one numeric NumPy archive per encounter. The index columns are `patient,visit,site,cohort`. The optional final column `fold` accepts a fixed development split numbered 0 through 4. Use the same fold for every visit from one participant. Leave this column blank outside development.

<details>
<summary>Visit archive and anatomical conventions</summary>

Name each archive `{patient}_{visit}.npz` using integer study codes. Store aligned volumes in depth, height, width order. Supply voxel spacing in millimetres in that order.

| Fields | Contents |
| --- | --- |
| `t2`, `dwi1500`, `adc`, `dce` | T2-weighted, diffusion, apparent diffusion coefficient and contrast-enhanced volumes |
| `spacing`, `coil`, `gland`, `sectors` | Voxel dimensions, sensitivity map, reviewed gland mask and sector labels |
| `reference`, `flow` | Baseline mask and three displacement channels mapping current coordinates back to baseline in millimetres |
| `history` | PSA, PSA density, elapsed months, treatment modality, prior impression and prior biopsy |
| `reviewed`, `cores`, `whole_mount` | Independent outline, specimen table and whole-mount indicator for verified visits |

Sector labels run from 1 to 12. Within each level, use anterior left, anterior right, posterior left and posterior right. Reserve zero for voxels outside the gland.

Modality codes 0 through 3 denote focused ultrasound, cryoablation, irreversible electroporation and focal laser ablation. Use −1 for an unavailable prior impression or biopsy. Each specimen row contains sector, grade group, focus length in millimetres and an in-field indicator.

For encounters without pathology, omit both `cores` and `whole_mount`. These encounters contribute to visit counts and stay outside the supervised sector analysis. Missing imaging sequences are reported separately.

</details>

## Reading the five folds

```sh
python -m moving_zone crossfit DATA FOLDS
```

`FOLDS` receives one model state per outer fold. Each run uses an inner fold to calibrate probabilities and select the operating point. The pooled analysis includes each eligible development participant once. Without supplied assignments, the software groups participants by site before allocating folds.

For a single prespecified fold, use a new file for `STATE`. The two evaluation commands reuse that state for the external sites and the silent surveillance window.

```sh
python -m moving_zone train DATA STATE
python -m moving_zone evaluate DATA STATE --cohort external
python -m moving_zone evaluate DATA STATE --cohort silent
```

The open pilot uses documented changes in biopsy targets and management plans. The `pathway` and `readers` modules summarize those decisions, reader agreement and workload. Clinical records remain subject to their original data agreements.

[Visit settings](code/visit.yaml) separate engineering choices from the adaptation budget. [The methods index](claim_to_code.json) connects manuscript sections and equations to the corresponding Python functions.

## A separate view of the treatment rim

The expression analysis compares an eight-gene hypoxia and fibrosis panel across primary prostate tumours from TCGA-PRAD and prostate tissue from GTEx v8. These data are independent of the MRI training cohorts.

Use the [public data sources](dataset_urls.txt) to prepare a directory named `PUBLIC`. Store the GDC file indexes as `rna.json` and `cnv.json`, the GTEx sample annotations as `samples.txt` and the compressed gene TPM matrix as `gene_tpm.gct.gz`. Keep downloaded STAR files under their original names.

```sh
python -m moving_zone.expression PUBLIC
```

The command matches expression and copy-number records by primary specimen and joins prostate annotations to GTEx matrix columns. Use `--tcga-list` and `--gtex-list` for study-specific sample selections. With complete expression files and one selected tumour specimen per participant, `--full` computes an exploratory standardized difference from mean log-transformed TPM across the panel.
