# QLDPC Project: Context and Handoff

Nov 26, 2026 · @Firdous

## How to use this document

This document gives a new chat everything it needs to continue the QLDPC work without asking Firdous to repeat herself.

- Add it to the project's knowledge, so every chat in the project can read it.
- At the start of a new chat, say which part you are working on, for example "continue with the pilot experiment" or "fill the Results section".
- When a decision is made or a step is finished, ask Claude to update the Status and Activity log sections, then replace the old copy in the project.

For Claude: treat this document as the record of past work. Check the Cautions section before stating anything as fact. Follow the Working preferences section in every reply.

## The project on one page

The goal is a second paper, aimed at a Q1 journal, that extends Firdous Kausar's published QLDPC image transmission paper to medical images.

| Item | Detail |
| --- | --- |
| Owner | Firdous Kausar, Assistant Professor, School of Applied Computational Sciences, Meharry Medical College, Nashville |
| Background | Her field is post-quantum cryptography and healthcare security. Explain quantum error correction steps plainly. |
| First paper | Al-Hinai, Asif, Kausar, Scientific Reports 16, 20608 (2026) |
| New paper, working title | Diagnosis-aware unequal QLDPC protection for quantum medical image transmission |
| Idea in one line | Rank image blocks by diagnostic importance, give QLDPC protection to the top ones within a qubit budget, and judge success by whether the diagnosis survives |
| Stage | First draft written in Overleaf. No experiments run yet. |

### The idea in plain words

Qubits are scarce, so only some image blocks can get error correction. The first paper protects blocks with high pixel variance. Variance measures texture. In a chest X-ray, a rib edge has high variance and a small lung nodule has low variance, so the rib gets protected and the nodule does not. The new paper protects the blocks a doctor needs, and checks whether an AI classifier gives the same diagnosis before and after transmission.

### Why this direction was chosen

Four extensions were considered on 23 Nov 2026. Firdous chose the first on 24 Nov.

1. Medical images with smarter importance (chosen).
2. Realistic noise with an AI decoder.
3. Adding a security layer (her home field).
4. Multi-level protection as an optimization problem.

Options 2 to 4 remain candidates for later papers.

## The first paper

The first paper is [Al-Hinai, Asif, Kausar, "Perceptually AMQE–QLDPC coding for quantum image transmission over amplitude-damping channels", Scientific Reports 16, 20608 (2026)](https://www.nature.com/articles/s41598-026-51130-9), published 5 May 2026, DOI 10.1038/s41598-026-51130-9.

### What it does

| Step | Detail |
| --- | --- |
| Source | Grayscale image, JPEG at quality factor 75, split into 8×8 blocks |
| Importance | Pixel variance of each block, compared with a threshold. High-variance blocks get 6 to 8 qubits per segment, smooth blocks fewer. |
| Encoding | AMQE (Adaptive Multi-Qubit Encoding): bits mapped to basis states, then an N-qubit Hadamard transform |
| Protection | Blocks with 6 or more qubits get a rate-1/2 QLDPC code, described as a bivariate bicycle (lifted product) code with distance about 12. Other blocks get AMQE only. |
| Decoder | BP-OSD (belief propagation plus ordered statistics decoding) |
| Channel | Amplitude damping, parameter 0.02 to 0.12 |
| Test | One 64×64 image, 30 trials per point, Python Monte Carlo calibrated against Qiskit-Aer |
| Baselines | AMQE only, AMQE with classical LDPC, quantum polar code, all at rate 1/2 |
| Main result | PSNR above 40 dB up to damping of about 0.08. SSIM near 0.98, against about 0.80 for the polar code above 0.08. |

### Gaps a reviewer of the new paper will ask about

The published text does not give these, so they must come from the co-authors or the simulation code:

- The exact code: \[\[n, k, d\]\] values, the defining polynomials, the check weight.
- Decoder settings: BP variant, number of iterations, OSD order.
- How a non-Pauli channel (amplitude damping) is handled in the decoder simulation.
- Whether syndrome measurements are noiseless.
- How the receiver learns which blocks are protected.
- The SSIM numbers differ between the abstract, the conclusion and a figure caption.

Future work listed in the first paper: color images, hardware-native codes, adaptive QEC, content-aware thresholds (entropy or saliency), real-hardware validation, combined noise, semantic-aware transmission.

## The follow-up paper: method and formulas

The method has four steps: build an importance map, score each 8×8 block, protect the best blocks within a qubit budget, and tell the receiver which blocks were protected. All of this is already written in the Overleaf draft.

### Pipeline

1. Split the image into L blocks of 8×8 pixels. Compress each block with baseline JPEG (quality 75) with a restart interval of one block, so an error stays inside its block. Block i gives a bit string of length B\_i.
2. Build an importance map M with values from 0 to 1.
3. Give each block a weight w\_i, the average of M over the block. The maximum is tested as an alternative.
4. Select blocks under the budget (Algorithm 1 in the draft).
5. Protected blocks: AMQE plus QLDPC. Other blocks: AMQE only.
6. Send the selection mask (L bits) on a classical side channel, assumed error-free.
7. Receiver: BP-OSD on protected blocks, inverse Hadamard, measurement, JPEG decoding.
8. An independent classifier checks whether the diagnosis is unchanged.

### Sources of the importance map

| Source | How | Role |
| --- | --- | --- |
| Expert region | Radiologist boxes or tumor masks | Upper bound only, since a sender does not have it |
| Classifier saliency | Grad-CAM from a small CNN at the sender | Main proposed method |
| Segmentation network | Small U-Net probability map | Alternative method |
| Pixel variance | Rule of the first paper | Baseline |

### Formulas in the draft

Error probability of an unprotected bit under amplitude damping (γ) and phase damping (λ). This is Proposition 1, derived during drafting and not yet checked by a co-author:

```latex
p_u(\gamma,\lambda)=\frac{1}{2}\left(1-\sqrt{(1-\gamma)(1-\lambda)}\right)
```

For amplitude damping alone this is about γ/4, from 0.005 at γ = 0.02 to 0.031 at γ = 0.12.

Pauli-twirled channel used to simulate protected blocks:

```latex
p_X=p_Y=\frac{\gamma}{4},\qquad p_Z=\frac{1}{2}-\frac{\gamma}{4}-\frac{1}{2}\sqrt{(1-\gamma)(1-\lambda)}
```

Probability that a block is corrupted, unprotected and protected (P\_L is the codeword failure rate, m\_i the number of codewords for block i):

```latex
\varepsilon_i^{u}=1-(1-p_u)^{B_i},\qquad \varepsilon_i^{p}=1-(1-P_L)^{m_i},\qquad m_i=\lceil B_i/k\rceil
```

Cost of protecting block i, and the budget as a fraction ρ of the cost of protecting everything (R is the code rate, 1/2):

```latex
c_i=B_i\left(\frac{1}{R}-1\right),\qquad C(\rho)=\rho\left(\frac{1}{R}-1\right)\sum_{i=1}^{L}B_i
```

Selection problem, with a\_i = 1 when block i is protected:

```latex
\min_{a\in\{0,1\}^{L}}\ \sum_{i=1}^{L}w_i\left[(1-a_i)\varepsilon_i^{u}+a_i\varepsilon_i^{p}\right]\quad\text{s.t.}\quad\sum_{i=1}^{L}a_ic_i\le C(\rho)
```

This is a 0-1 knapsack problem. The draft solves it greedily by gain per qubit, g\_i / c\_i, with g\_i = w\_i (ε\_i^u − ε\_i^p). At low noise the ranking reduces to the weight w\_i alone, which needs no channel knowledge (called top-K selection).

A point made in the draft: high-variance blocks have long bit strings and cost more qubits, so at the same budget the variance rule protects fewer blocks.

## Evaluation plan

Every scheme gets the same qubit budget, so the only difference is which blocks are protected.

### Datasets

| Dataset | Content | Region labels | Role | Download status |
| --- | --- | --- | --- | --- |
| [PneumoniaMNIST (MedMNIST+)](https://zenodo.org/records/10519652) | Chest X-ray, pneumonia or normal. 5,856 images: 4,708 train, 524 validation, 624 test. Sizes 28, 64, 128, 224. | None | Main benchmark, saliency-based selection | Downloaded, checksums verified |
| [VinDr-CXR](https://physionet.org/content/vindr-cxr/) | 18,000 chest X-rays | Radiologist bounding boxes | Expert-region upper bound | Not downloaded. Needs PhysioNet credentialing, CITI training and a signed data use agreement. |
| [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025/) | 6,000 contrast-enhanced T1 brain MRI, 4 classes, 5,000 train and 1,000 test | Pixel-wise tumor masks | Second modality and segmentation task | Not downloaded. Needs a Kaggle sign-in. |
| BraTS | Brain MRI, four sequences | Expert tumor masks | Optional | Not started |

Image size matters: a full chest X-ray shrunk to 64×64 loses small nodules. The plan is 64×64 for PneumoniaMNIST and 128×128 or 224×224 for the other two, with findings that stay visible at that size.

### Models

| Model | Job | Choice in the draft |
| --- | --- | --- |
| Sender model | Makes the Grad-CAM importance map | ResNet-18 |
| Evaluator | Judges the diagnosis after transmission | DenseNet-121, trained separately |
| Segmentation | Second task on MRI | U-Net, scored with Dice |

The evaluator must never help build the importance map. Otherwise the method only protects what its own judge looks at.

### Compared schemes

No protection, uniform protection, random selection, variance (first paper), entropy, saliency (proposed), segmentation (proposed), expert region (upper bound). One code baseline from the first paper is kept for continuity.

### Experiments

| # | Question | Output |
| --- | --- | --- |
| E1 | Does importance-guided selection beat variance at equal budget? | Diagnosis agreement and AUC against damping |
| E2 | How few blocks need protection? | Sweep of the budget fraction from 0.1 to 1.0 |
| E3 | Does it hold under amplitude plus phase damping? | Same curves, and a check of Proposition 1 |
| E4 | Which importance source works best? | Ablation table |
| E5 | Do PSNR and diagnosis disagree? | Scatter plot and example images |
| E6 | How reliable is the saliency map? | Hit rate against VinDr-CXR boxes, failure cases |
| E7 | What does it cost? | Qubits, ancilla, mask bits, compute time |

### Metrics

Diagnosis agreement rate (same predicted label before and after transmission), AUC, sensitivity, specificity, PSNR and SSIM inside the expert region, whole-image PSNR and SSIM, Dice, logical error rate. Statistics: 95% bootstrap confidence intervals over images, McNemar's test for paired comparisons. One script should generate every number in the paper.

### Pilot first

Run 50 images before the full experiments. The main hypothesis can fail: noise in unprotected background blocks may still confuse the classifier.

## Where everything lives

The work sits in three places: an Overleaf project, a planning document, and a folder on Firdous's Mac.

| Asset | Location | What it holds |
| --- | --- | --- |
| Paper draft | [Overleaf project "Diagnosis-Aware QLDPC Protection for Quantum Medical Image Transmission"](https://www.overleaf.com/project/6b072693d1e57a71e7bb4123) | `sn-article.tex` (the draft) and `sn-bibliography.bib` (60 references) |
| Paper outline | [Paper Outline: Diagnosis-Aware QLDPC Protection for Quantum Medical Image Transmission](https://claude.ai/artifact/BH5H4W3qQpryooSwcqqfzS) | Research questions, section plan, experiments, reviewer objections, work plan, open decisions |
| Local folder | `/Users/firdous/Diagnosis-Aware_QLDPC_Protection_QMIT` on her MacBook | Datasets, download script, dataset instructions |

### Overleaf details

- Template: Springer Nature `sn-jnl.cls`, option `sn-mathphys-num` (numbered references), compiled with pdfLaTeX.
- Last compile on 26 Nov 2026: 21 pages, 0 errors, no undefined citations.
- Open items appear as red `[TBD: ...]` text. The macro `\TBD{}` and the figure placeholder macro are defined in the preamble and must be removed before submission.
- Figure 1 (the pipeline) is drawn in TikZ inside the file. Other figures are placeholder boxes.
- Firdous is the only author listed so far.

### Local folder contents

| Path | Content |
| --- | --- |
| `download_datasets.sh` | Downloads PneumoniaMNIST from Zenodo and checks MD5 sums. Tries Kaggle for BRISC if the Kaggle tool is set up. |
| `README_DATASETS.md` | Step-by-step access instructions for each dataset |
| `datasets/pneumoniamnist/` | `pneumoniamnist.npz`, `_64.npz`, `_128.npz`, `_224.npz`, about 315 MB in total |
| `datasets/brisc2025/` | Empty |
| `datasets/vindr-cxr/` | Empty |

Each `.npz` file holds `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`, `test_labels`.

### Practical notes for Claude

- Claude's shell cannot reach Zenodo, Kaggle or PhysioNet. Downloads must be run by Firdous in her own Terminal or browser.
- Kaggle and PhysioNet need her own sign-in. Claude does not enter credentials or sign agreements.
- The simulation code of the first paper has not been located. Ask who holds it before planning any implementation.

## Status

The paper is planned and drafted. Nothing has been implemented or run.

### Done

- Direction chosen (24 Nov 2026).
- Full outline written.
- PneumoniaMNIST downloaded and verified.
- First draft in Overleaf: abstract, introduction, related work, system model, proposed method, experimental setup, limitations.
- 60 references checked and added to the `.bib` file.

### Written as placeholders in the draft

- Results: seven subsections (E1 to E7) with empty tables and figure boxes.
- Discussion and Conclusion.
- Result sentences in the abstract.
- Declarations: funding, competing interests, code availability, author contributions, AI-tool disclosure.

### Values still missing in the draft

- QLDPC code parameters, polynomials and check weight.
- BP-OSD settings.
- Confirmation that the simulator uses the Pauli-twirled channel and noiseless syndromes.
- Rule for concealing a block that cannot be decoded.
- Image size for VinDr-CXR and BRISC, and the list of findings kept.
- Phase damping values for the combined noise model.
- Number of test images and channel runs per image.
- Clean-image accuracy of each model, training settings, seeds.
- Simulator name, hardware, code repository.

### Decisions still open

- [ ] Who holds the first paper's simulation code, and will Al-Hinai and Asif be co-authors?
- [ ] Who runs and checks the QLDPC simulation?
- [ ] Image size per dataset: 64, 128 or 224.
- [ ] Two protection levels, or three with a second code.
- [ ] Target journal.
- [ ] Number of test images and channel runs.
- [ ] Compute: GPU for classifiers, CPU time for Monte Carlo runs.
- [ ] Public code release with a DOI.

### Next steps, in order

1. Locate the simulator and reproduce one curve from the first paper.
2. Get BRISC from Kaggle. Start the PhysioNet application for VinDr-CXR.
3. Train the sender and evaluator classifiers on PneumoniaMNIST and record clean-image AUC.
4. Build importance maps and block weights. Draft the example figure (variance map against saliency map).
5. Add budget-based selection and the combined noise channel to the simulator. Run the 50-image pilot.
6. Go or no-go on the pilot, then the full experiments E1 to E7.
7. Fill Results, Discussion, Conclusion and the abstract numbers.

The outline estimates about 18 weeks of part-time work, and four to six weeks more if the simulator must be rebuilt.

## Cautions

Seven items in the work so far are unverified. Do not present them as settled.

| Item | What is and is not verified |
| --- | --- |
| The 60 references | Authors, title, venue, volume, pages, year and DOI were checked: 57 against Crossref records and 3 against arXiv pages, on 26 Nov 2026. The papers were not read in full. |
| Descriptions of prior work | Based on titles and abstracts. The comparison table in Related work must be re-checked against the full texts. |
| The novelty claim | "No prior study selects blocks by diagnostic importance" rests on quick searches. A full literature search is still needed. |
| Proposition 1 and the twirled-channel formulas | Derived by Claude during drafting. A co-author should verify them. |
| JPEG with a restart interval of one block | A design choice made during drafting. It differs from the first paper and must match the implementation. |
| Journal quartiles | The candidate journals (IEEE JBHI, IEEE Transactions on Quantum Engineering, EPJ Quantum Technology, Computers in Biology and Medicine) were not checked in JCR or SJR. |
| Dataset details | VinDr-CXR split, licenses and exact access terms should be confirmed on the dataset pages. The download script was syntax-checked by Claude and then run successfully by Firdous for PneumoniaMNIST only. |

Two framing points the draft already respects:

- The paper does not claim any advantage over classical channels. It studies reliable delivery of classical image data over a quantum link.
- Related groups, mainly Jayasinghe and Fernando at Strathclyde, publish on "semantic" quantum image transmission. The paper should stress QLDPC, medical data and the diagnosis metric, and avoid leaning on the word "semantic".

## Working preferences

Replies to Firdous should be in simple, plain English with real-world examples.

### In chat

- Reply in English.
- Lead with the answer. Keep sentences short.
- Explain each technical idea with an everyday example, such as the rib and the lung nodule, or packing a suitcase for the qubit budget.
- Say plainly when something is unverified or when a request cannot be done, and give the next practical step.

### In paper text

The writing should meet Q1 journal standards and avoid the common marks of AI-written text.

- Avoid words such as delve, pivotal, crucial, robust, leverage, enhance, comprehensive, landscape, foster, underscore, realm, moreover, furthermore, and "however" as a sentence opener.
- At most one em dash and one non-list colon per paragraph.
- No bullet lists where every item starts with a bold term and a colon.
- No empty "-ing" endings such as "highlighting the importance of".
- Do not default to lists of exactly three items.
- No inflated or promotional phrases, and no "it is not X, it is Y" constructions.
- Name sources for claims. No "experts believe".
- No summary sentences that repeat the paragraph, and no grand-theme filler.
- State trade-offs and weaknesses honestly.

### Paper conventions already in use

- Springer Nature template, numbered citations, British spelling in places ("modelled", "tumour"). Pick one spelling for the final version.
- Every value that depends on the implementation is marked with a red TBD and is never invented.

## Related ideas outside this paper

Four other ideas came up in the same discussions. They are recorded here so they are not lost, and none is part of the current paper.

| Idea | Summary | Status |
| --- | --- | --- |
| Realistic noise with an AI decoder | Combined and drifting noise, with a neural or noise-aware decoder compared against BP-OSD | Candidate for a later paper |
| Security layer | Authenticate the selection mask with ML-DSA, add a quantum one-time pad before QLDPC encoding, write a threat model | Candidate for a later paper, close to Firdous's own field |
| Multi-level protection | Several code strengths under one qubit budget, as an optimization problem | Candidate for a later paper, and listed as a limitation of the current one |
| Quantum federated learning for bipolar disorder detection | A separate PhD-student topic: hybrid quantum-classical model trained across clinics, protected with post-quantum cryptography | Separate from the QLDPC paper |

Notes on the PhD-student topic:

- Using bipolar detection as the test task for the QLDPC paper was advised against, because MRI-based bipolar classifiers are too weak to separate channel errors from classifier errors.
- Closest baseline found: [Gupta, Maurya, Dhere and Chaurasiya, hybrid federated learning for mental healthcare with clustered and quantum approaches](https://inspirehep.net/files/ce0cd7c5b8c3c0da95b61d14a0f6a3db). Its journal, year and DOI were not confirmed.
- Data is the bottleneck. The student's available data type (EEG, MRI, voice or wearable) has not been stated.

## Activity log

| Date | What happened |
| --- | --- |
| 26 Nov 2026 | First draft and 60 verified references written into Overleaf. Compiled: 21 pages, 0 errors. This handoff document created. |
| 25 Nov 2026 | Local folder connected. Download script and dataset README written. Firdous ran the script: PneumoniaMNIST downloaded, checksums verified. BRISC and VinDr-CXR still need her sign-in. |
| 24 Nov 2026 | Direction chosen: medical images with diagnostic importance. Full paper outline written. |
| 23 Nov 2026 | First paper reviewed. Four extension directions proposed. PhD-student topic (bipolar detection, quantum federated learning) discussed. |
