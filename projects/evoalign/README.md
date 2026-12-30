# EvoAlign on UCIT

Run from the repository root with gcltuner-env active. Each experiment has its
own config.py and run_all.sh. The scripts put projects/evoalign first on
PYTHONPATH to load its PEFT 0.4.0 fork. They use SwanLab like the LoRA scripts.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash projects/evoalign/experiments/ucit_vicuna_v15_7b/run_all.sh
CUDA_VISIBLE_DEVICES=0,1 bash projects/evoalign/experiments/ucit_llava_v15_7b_pret/run_all.sh
CUDA_VISIBLE_DEVICES=0,1 bash projects/evoalign/experiments/ucit_llava_v15_7b_inst/run_all.sh
```

Choose one command. Vicuna starts with a new projector. PreT loads the
pretrained projector on Vicuna. Inst uses the instruction-tuned LLaVA weights
and their projector. All use the configured UCIT image and offline token paths.
Use a fresh WORK_DIR for a different order or a new run.

Set task_orders in config.py. An empty list selects the six tasks in order.
For [3, 0], expert 0 learns IconQA and expert 1 learns ImageNet-R.
The total LoRA rank is 96 over six slots (16 per expert, scale 192/96).
Only seen experts are allocated. The base projector and shared ITAA weights
train at stage 0. Later experts inherit the previous experts before optimizer
construction. Existing experts remain frozen.

## Stage artifacts

1. A separate process loads cached training features or extracts a missing split.
   The router learns from diagonal Gaussian replay and saves its weights,
   statistics and dataset order in router/taskN.pth. Stage 0 has one choice.
2. torchrun trains with ZeRO-2. The task hook writes taskN/final.pth with
   all seen experts, projector, ITAA, task order and router. It needs the
   original frozen backbones. Keep the DeepSpeed last_checkpoint separately
   for optimizer state.
3. A fresh test process loads final.pth and evaluates all seen datasets.
   eval_cl.py aggregates the matrix after the last stage.

To run just one stage after its predecessor completed, for example stage 1:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash projects/evoalign/scripts/train.sh 1 \
    projects/evoalign/experiments/ucit_vicuna_v15_7b/config.py \
    work_dirs/evoalign/ucit_vicuna_v15_7b
```

## Differences from the archived implementation

The text representation is CLIP pooler_output instead of the causal first token.
Routing is per example, and both projector and language experts use normalized
top-k weights. The router uses MiniBatchKMeans with diagonal variance,
balanced replay and a fixed training schedule. It never uses test features
for checkpoint selection. Recompute statistics for this implementation.
Historical checkpoints and metrics are not interchangeable with these runs.

## CPU regression check

```bash
PYTHONPATH="$PWD/projects/evoalign:$PWD" CUDA_VISIBLE_DEVICES="" \
    python projects/evoalign/tests/test_stages.py
```

## Offline router experiments

From the repository root with gcltuner-env active, run these commands in order.

```bash
CUDA_VISIBLE_DEVICES=0 bash projects/evoalign/scripts/extract_features.sh
CUDA_VISIBLE_DEVICES=0 bash projects/evoalign/scripts/train_router.sh
```

The extraction script uses the first visible GPU or falls back to CPU. It writes
FP32 vision (1024), text_first (768) and text_pooled (768) tensors for each
dataset under ~/mydata/features/ucit_clip_vit_large_patch14_336. Train and
test files have separate completion manifests. Repeating the command skips
complete splits. Use --force after changing image contents or preprocessing.
Use --split train or --split test to extract just one split.

The standalone router command requires complete caches. It writes router/taskN.pth
and accuracy.csv under work_dirs/evoalign_router/<experiment>/<timestamp>.
Set WORK_DIR to use a fresh output directory and CONFIG to switch experiments.
All experiments default to ucit_vicuna_v15_7b unless CONFIG is set for the scripts.
Each row reports top-1 dataset identification on seen tasks. Macro averages
task accuracies, micro divides total correct by total samples. Stage 0 has
only one candidate. Test samples never enter replay or checkpoint selection.

```bash
bash projects/evoalign/scripts/train_router.sh --clusters 20 --epochs 50 --lr 0.0005
bash projects/evoalign/scripts/train_router.sh --task-orders 3 0 --feature-type vision
bash projects/evoalign/scripts/train_router.sh --feature-type text --text-feature first
```

Use --limit 2 with both scripts for a smoke run. This writes a separate
smoke_2 subdirectory under the feature root. Pass --feature-dir to both
commands to choose another root. For reevaluation specify the original
task order, feature directory and limit when applicable.

```bash
export PYTHONPATH="$PWD/projects/evoalign:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python projects/evoalign/tools/eval_router.py projects/evoalign/experiments/ucit_vicuna_v15_7b/config.py \
    --work-dir "$WORK_DIR"
```

For joint experiments configure router.feature_type and router.text_feature
in config.py so the inference head matches training. ITAA always uses pooled
text. The standard run_all.sh fits its own stage routers from the cache,
extracting missing train splits on demand. It still runs CLIP online for
multimodal training and generation.
