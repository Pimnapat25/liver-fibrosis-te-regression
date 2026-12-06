# Liver stiffness (TE, kPa) regression from elastography ultrasound

CU Liver Fibrosis Severity Prediction, Super AI Engineer Season 5 (Kaggle community competition by Chulalongkorn University and AIAT), May 2025. Team result: 2nd Runner-up. Team project; this repo is a clean rewrite of the experiments in my folder. My part: the experiments in this repo (the CNN regressors and the MedGemma LoRA runs); the teammate's per-view RadImageNet model is not included.

## Highlights

- Image + tabular regression of liver stiffness (TE, kPa) from shear-wave elastography ultrasound.
- Backbones compared: ImageNet ResNet18 and ResNet50 vs a RadImageNet DenseNet121 pretrained on medical images.
- Class-weighted L1 loss for the rare high-fibrosis stages, and staged unfreezing (last ResNet block first, then the full network).
- MedGemma-4B vision-language model fine-tuned with LoRA (optional 4-bit QLoRA) to answer with the TE value as text.
- Found and fixed a data leak: the original oversampled before splitting; this repo splits by subject first.

## Question

Given one shear-wave elastography (SWE) ultrasound image, its probe view and its SWE fibrosis stage, predict the liver stiffness measured by transient elastography, TE in kPa. It is a regression target, but the stage input already says a lot about it, so the real question is how much the image adds on top of view and stage.

## Data and split

Organizer data, not included (schema in [data/README.md](data/README.md)). `train.csv` has **1,772** images with `subject`, `image_name`, `view`, `SWE fibrosis stage`, `TE(kPa)` and `TE result`; the test file has **433** images with view and stage given. Views are nearly balanced (Intercostal **598**, Liver/RK **588**, Subcostal_hepatic_vein **586**). Stages are not: F0-1 **1,475**, F2 **195**, missing (`-`) **46**, F4 **36**, F3 **20**.

Rows carry a `subject` ID, and images from one subject are not independent, so this repo splits by subject (`GroupShuffleSplit`, 20% validation, seed 42) and only then oversamples stages inside the train split. The competition notebooks split by row; see "What didn't work".

## Baseline

ImageNet ResNet18 with a small MLP on label-encoded view and stage (concatenated before a 64-unit regression head), plain L1 loss, Adam 1e-4, luma histogram equalisation on the input, 80/20 random row split. A second quick baseline was AutoGluon `MultiModalPredictor` on image path + tabular columns with a 120 s time limit. Neither baseline is ported; their validation numbers came from the leaky split type described below, so they are not reported.

## Method

Two families were tried.

**CNN regressor** (`src/liver_te/`, configs `cnn_resnet50.yaml` and `cnn_radimagenet_densenet121.yaml`):

- Inputs: 224x224 image plus one-hot view (and optionally one-hot stage, as in the ResNet18 baseline). Optional gamma correction and luma histogram equalisation (`preprocessing.py`). Train augmentation: rotation 10 deg, 2% translate/scale, horizontal flip, and for DenseNet a 10% brightness/contrast jitter.
- Model: backbone features concatenated with a tabular MLP (32 -> 16), then an MLP head to one output. Backbone from config: `resnet18`, `resnet50` or `densenet121`, initialised from ImageNet or from a local RadImageNet checkpoint.
- ResNet50 run: class-weighted L1 (inverse stage frequency), Adam 3e-5, ReduceLROnPlateau on validation MAE. Staged unfreezing: for 5 epochs only `layer4` and the heads train, then the whole backbone trains at 1e-5. 30 epochs; best checkpoint by stage-weighted WMAE.
- RadImageNet DenseNet121 run: plain L1, Adam 1e-4, ReduceLROnPlateau (patience 3), 10 epochs, best by MAE. RadImageNet weights come from CT/MRI/ultrasound images rather than natural photos, which was the reason to try them.
- Teammate's component, not included: one RadImageNet ResNet50 per view, trained on TE min-max normalised within each stage and mapped back with the stage's min/max at test time.

**MedGemma LoRA** (`src/liver_te/medgemma/`, config `medgemma_lora.yaml`): treat the task as visual question answering. `google/medgemma-4b-it` gets the image plus a prompt with view and stage and is trained to answer `<output><te_kpa>7.4</te_kpa></output>`. LoRA (r 16, alpha 16, dropout 0.05) on all linear layers of the language model with TRL's `SFTTrainer`; padding and image tokens are masked out of the loss. Effective batch 4 (1 x 4 accumulation), lr 2e-4, linear schedule, 3% warmup, bf16, gradient checkpointing. Stages smaller than the second-largest are oversampled up to it in the train split. Runs I did: 4-bit NF4 base, plain-sentence prompt, 10 epochs; then bf16 base, XML prompt, vision tower frozen, 3 epochs (the shipped config). An image-only variant (no text context, LoRA r 32) was also started.

The local metric was WMAE. Two versions appear in the notebooks and both are in `metrics.py`: weights 1 / (stage frequency), and weights 1 / y_true. The competition's official weighting is not recorded in my notebooks.

## What didn't work

- **Leaky validation in the best-logged CNN run.** The ResNet50 notebook oversampled every stage to the size of the largest one on the full data (after concatenating a second team-made CSV whose origin the notebook does not record), and only then made a stratified 80/20 split. Copies of the same image ended up in both train and validation, and so did images of the same subject. Its best validation WMAE is therefore not a real estimate and is not reported. The DenseNet notebook balanced before splitting in the same way, and the ResNet18 baseline split by row. This repo fixes it: split by subject first, oversample only the train split, and use only `train.csv`.
- **Class weights that did nothing.** In that same run the stage weights were computed after balancing, so they were close to uniform and the "weighted" L1 was close to plain L1. Here the metric weights come from the train split before oversampling. The loss weights still follow the original (computed on the frame the loss sees), so with `oversample: max` they stay near-uniform.
- **RadImageNet loading was unchecked.** Weights were loaded with `strict=False` and nothing checked how many keys matched, so a naming mismatch would silently leave the backbone random. `model.py` now counts matched tensors and fails if none match.
- **"Frozen" vision tower still got adapters.** The MedGemma run set `requires_grad=False` on the vision tower and then applied LoRA with target `all-linear`, which also wraps the vision tower's linear layers (checked on a tiny Gemma 3 model in the tests). Here the vision tower is excluded from the LoRA targets.
- **Prompt mismatch at inference.** The MedGemma inference cell built the plain-sentence prompt, while the adapter had been trained on the XML prompt, and it decoded the whole sequence including the prompt. `generate_te` reuses the training prompt and decodes only new tokens.
- **A regression head on MedGemma's vision tower** (mean-pooled SigLIP features -> MLP, MSE loss) was sketched but errored before training.
- **SAM cropping.** Cropping each image to the largest Segment Anything (ViT-H) mask, then a ResNet18 on min-max normalised TE with MSE and no validation split, was an early approach; it was dropped and is not ported.
- AutoGluon `MultiModalPredictor` (default and a ViT-B/16 config) was tried as a quick baseline and not pursued.

## Next steps

- Rerun both CNN configs and the MedGemma config with the subject-level split and report validation MAE and both WMAE variants side by side.
- Compare against a no-image baseline (mean TE per view and stage) to measure what the image adds.
- Score the MedGemma adapters: parse rate of `<te_kpa>` and MAE on validation.
- Try the per-stage target normalisation from the teammate's run inside the shared pipeline.

## How to reproduce

```bash
pip install -r requirements.txt -e .        # CPU is enough for the dry runs
pip install -r requirements-gpu.txt         # MedGemma (CUDA, bitsandbytes for 4-bit)

# Offline checks on synthetic data (random-noise images, 12 fake rows, random-init resnet18 /
# tiny random Gemma 3); no private data or network needed
python scripts/train.py    --config configs/cnn_resnet50.yaml  --dry-run
python scripts/evaluate.py --config configs/cnn_resnet50.yaml  --dry-run
python scripts/train.py    --config configs/medgemma_lora.yaml --dry-run
pytest -q

# Real runs (put the data under data/, see data/README.md)
python scripts/train.py    --config configs/cnn_resnet50.yaml
python scripts/evaluate.py --config configs/cnn_resnet50.yaml
python scripts/train.py    --config configs/cnn_radimagenet_densenet121.yaml   # set model.weights first
python scripts/train.py    --config configs/medgemma_lora.yaml                 # GPU, accept the MedGemma terms on Hugging Face
python scripts/evaluate.py --config configs/medgemma_lora.yaml
```

The MedGemma dry run does not load the real processor or weights; it checks prompt formatting, label masking, the `SFTConfig`, LoRA construction and one optimisation step on a tiny random Gemma 3. The real collate function and generation path have not been run in this repo.

## Based on

- Deep Residual Learning for Image Recognition (He, Zhang, Ren, Sun, 2015) - https://arxiv.org/abs/1512.03385
- Densely Connected Convolutional Networks (Huang, Liu, van der Maaten, Weinberger, 2016) - https://arxiv.org/abs/1608.06993
- RadImageNet: An Open Radiologic Deep Learning Research Dataset for Effective Transfer Learning (Mei et al., 2022) - https://doi.org/10.1148/ryai.210315
- MedGemma Technical Report (Sellergren et al., 2025) - https://arxiv.org/abs/2507.05201
- LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021) - https://arxiv.org/abs/2106.09685
- QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers, Pagnoni, Holtzman, Zettlemoyer, 2023) - https://arxiv.org/abs/2305.14314
- Fine-tune MedGemma with Hugging Face (Google Health, 2025, Apache-2.0; the SFT code follows it, see NOTICE) - https://github.com/google-health/medgemma/blob/1e06f300a0141d628eb3929527375ae3ad7350d1/notebooks/fine_tune_with_hugging_face.ipynb
