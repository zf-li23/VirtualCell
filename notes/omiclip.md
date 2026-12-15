---
node: OmiCLIP
status: done
filled: 2026-12-14
---

# OmiCLIP

> A CLIP-style dual encoder that aligns H&E tissue patches with "gene sentences" built from the top-expressed genes of paired Visium spots, used as the backbone of Loki, a platform for alignment, annotation, decomposition, retrieval and expression prediction across histology and transcriptomics.

| At a glance | |
|---|---|
| Architecture | Contrastive dual encoder following CoCa: ViT image encoder (224×224 input) and causal-masking Transformer text encoder (76 tokens) |
| Input | H&E patch cropped to the Visium spot; text sentence of the top 50 expressed gene symbols of that spot (housekeeping genes removed, ranked by expression) |
| Objective | Image–text contrastive loss between paired patch and gene sentence |
| Parameters | not reported |
| Training data | ST-bank: 2.2 million patch–transcriptome pairs from 1,007 Visium samples, 113 studies, 32 organs; trained 20 epochs on one A100 |

## 1. Problem and motivation

Pathology foundation models (UNI, GigaPath) model images only, and visual–language models (PLIP, CONCH) pair images with captions, which carry little molecular information. Single-cell foundation models, on the other side, ignore histology. Methods that combine histology with omics were task specific. The authors wanted one pretrained model that places tissue images and transcriptomes in the same space, so that scRNA-seq, bulk RNA-seq or even a marker-gene list can be used directly to interpret H&E images, and so that downstream tools for 3D tissue reconstruction and cheaper image-based profiling can share a backbone.

## 2. Core idea

Treat a spot's transcriptome as text. Following [GenePT](genept.md) and [Cell2Sentence](cell2sentence.md), each Visium spot is written as a space-separated string of its top-ranked gene symbols. Ranking (as in [Geneformer](geneformer.md)) rather than raw counts is argued to reduce batch effects and sequencing-depth sensitivity. Once transcriptomes are sentences, a standard image–text contrastive framework can be trained on public Visium data, where every spot comes with a perfectly co-registered image patch.

The second idea is that the aligned embedding space itself is the product: each Loki tool is a simple, mostly classical algorithm (point-set registration, Tangram-style deconvolution, nearest-neighbour retrieval, similarity-weighted averaging) run on OmiCLIP embeddings instead of raw expression or pixels.

## 3. Method

### 3.1 Overview

```text
Visium spot ──► top-50 genes (ranked, no housekeeping) ──► "MYH7 TNNT2 ACTC1 ..." ──► text encoder ─┐
                                                                                               ├─► contrastive alignment (768-d)
H&E patch at spot (224×224) ─────────────────────────────────────────────────────► ViT encoder ─┘

Loki on top of the shared space:
  Align      : embeddings of two sections (ST or H&E) ──► coherent point drift registration
  Annotate   : patch embedding · embedding of bulk RNA-seq or marker-gene sentence ──► cosine similarity map
  Decompose  : patch/spot embeddings + scRNA-seq embeddings ──► Tangram optimisation ──► cell-type fractions
  Retrieve   : image query ──► nearest transcriptomes in ST-bank
  PredEx     : expression = similarity-weighted sum over reference ST spots
```

### 3.2 ST-bank and gene sentences

ST-bank collects Visium samples with high-resolution H&E images from 113 studies across healthy tissue, cancer, heart failure, Alzheimer's disease and other conditions. Ensembl IDs are converted to symbols, housekeeping genes are removed, and the 50 highest-expressed genes per spot form the sentence. Robustness checks add Gaussian noise to images and downsample UMI counts (from groups with medians of 11,792, 4,512 and 615 UMIs); paired-embedding similarity stays more stable than for PLIP and OpenAI CLIP.

### 3.3 Loki modules

- **Align** embeds every spot or patch with OmiCLIP and registers the two point clouds with an adapted coherent point drift (CPD), which allows non-rigid warping while preserving topology. By default OmiCLIP is first fine-tuned on the target slide's image–sentence pairs (10 epochs).
- **Annotate** encodes a bulk RNA-seq profile or a marker-gene list (e.g. "TP53 EPCAM KRAS … DSP" for tumour) as a sentence and scores every patch by cosine similarity; zero-shot classification picks the highest-scoring class. Similarities can be min–max normalised and summed with PLIP's natural-language prompt scores.
- **Decompose** replaces gene expression with OmiCLIP embeddings inside Tangram's optimisation, so a scRNA-seq reference can deconvolve either Visium spots or bare H&E patches. A non-maximum-suppression-like step sharpens the spatial probability maps. Fine-tuning (5 epochs) is recommended.
- **Retrieve** returns the ST-bank transcriptomes most similar to an image query.
- **PredEx** predicts expression for an image patch as a weighted sum of reference spot expression, with weights from image–transcriptome similarity, so no regression head is trained.

### 3.4 Training

Initialised following CoCa settings and trained with the symmetric contrastive loss for 20 epochs, local batch size 64, on a single 80 GB A100.

## 4. Results

| Task | Setting | Main result |
|---|---|---|
| Embedding quality | Calinski–Harabasz score on 95 annotated ST-bank samples and Leiden clusters elsewhere | CH score increases significantly after contrastive training for both encoders; image embeddings beat UNI and GigaPath on this metric |
| Alignment | 8 adjacent small-intestine sections | Median PCC 0.67–0.80 (image-to-ST) and 0.62–0.83 (ST-to-ST); PASTE −0.25 to 0.39, GPSA 0.27–0.56; CPD on PCA embeddings significantly worse |
| Alignment | 2 ovarian carcinosarcoma sections | Median PCC 0.88 (ST-to-ST) and 0.86 (image-to-ST) vs PASTE 0.26, GPSA 0.43, CAST 0.71 |
| Alignment ablation | ovarian carcinosarcoma | pretrain + fine-tune PCC 0.86, pretrain only 0.85, from scratch 0.53 |
| Zero-shot annotation by marker genes | CRC7K, WSSS4LUAD, LC25000, PatchCamelyon | Weighted F1 0.59–0.96 vs OpenAI CLIP 0.03–0.34; PLIP 0.5–0.93; Loki + PLIP best on all four |
| Decomposition | In-house TNBC with Xenium ground truth, 12 methods | Loki ST mode and image mode rank first and second (impact scores 1.32, 1.11) vs Tangram, CARD, Cell2location, RCTD etc. (0.87 to −1.82); swapping in scGPT/scFoundation/Geneformer embeddings ranks 6th/8th/9th |
| Image→transcriptome retrieval | Held-out ST samples, Recall@5%/10% | e.g. brain 0.125/0.227, test set 0.117/0.208, about 2–3× OpenAI CLIP and PLIP |
| Expression prediction | 39 normal heart samples, top 300 genes | Best MSE in 28/39 and best PCC in 16/39 vs Hist2ST, HisToGene, BLEEP, mclSTExp |

The most transferable lesson is that marker-gene sentences work as zero-shot class prompts for pathology images, and they complement natural-language prompts: on CRC7K, PLIP misclassified 63% of tumour epithelium as stroma, and the combination reached 93% recall. Caveats: several baselines are weak for the setting (OpenAI CLIP is not a pathology model); most alignment and decomposition results use per-slide fine-tuning; retrieval is judged by image similarity of the retrieved pair because ground-truth transcriptomes are absent; and averaging image and transcript embeddings for alignment did not beat single-modality embeddings.

## 5. Related work

- **[GenePT](genept.md)** and **[Cell2Sentence](cell2sentence.md)**: source of the "expression as ranked gene-symbol text" representation that OmiCLIP feeds to its text encoder.
- **[Geneformer](geneformer.md)**, **[scGPT](scgpt.md)**, **[scFoundation](scfoundation.md)**: expression-only foundation models used as drop-in embedding baselines in Loki Decompose, where they ranked below OmiCLIP.
- **[STPath](stpath.md)**: a later histology-to-ST model that is generative (predicts expression of tens of thousands of genes per spot) rather than contrastive, addressing exactly the "not generative" limitation stated here.
- **[PLIP](https://doi.org/10.1038/s41591-023-02504-3) / [CONCH](https://doi.org/10.1038/s41591-024-02856-4)**: image–caption contrastive models; OmiCLIP swaps captions for transcriptomes and is shown to be complementary to PLIP.

## 6. Limitations and open questions

- Contrastive, not generative: PredEx and Retrieve can only return combinations of reference transcriptomes, not new expression profiles.
- The gene sentence keeps only the top 50 genes and drops magnitudes, so low-expressed but informative genes (e.g. many transcription factors) are invisible to the text encoder.
- Spot-level only (Visium 55 µm); single-cell resolution is approximated by pseudo-spots from Xenium or Visium HD.
- Many headline results depend on fine-tuning on the target slide, which blurs how much comes from pretraining (though the ovarian alignment ablation shows pretrain-only is close).
- Data scale is small relative to general CLIP models, and rare conditions are underrepresented; the paper itself names this as the main limitation.
- Which pretrained weights initialise the encoders is only described as "following CoCa settings"; the main text does not state whether general-domain CoCa weights were used.
