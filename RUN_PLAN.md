# Run plan: every notebook, in order

Upload each notebook from `notebooks/` with **Create → New Notebook → File → Import Notebook**, set the
accelerator and internet in the right panel, attach the inputs (**+ Add Input**), then
**Save Version → Save & Run All (Commit)**. Check the inputs are listed under *Input* before you click Save.

"Output of X" means: **+ Add Input → Your Work → Notebooks → X**. Always attach the **latest successful version**.
If you re-run a notebook, open the *Input* panel of the notebooks that use it and switch them to the new version
(or remove and re-add the input).

## Done already

| # | Notebook | Result |
|---|---|---|
| 00 | 00_setup_data | dataset **irp-base** |
| 01 | 01_sparse (first run) | BM25, RM3, SPLADE, BM25+q2d runs |
| 02a | 02a_dense_vectors | BGE fp16 vectors |
| 02b | 02b_dense (first run) | `bge`, `bge+q2d` runs |

## Still to run

| Step | Notebook | Accelerator | Internet | Inputs to attach | Time | Notes |
|---|---|---|---|---|---|---|
| 1 | **03a_qe_inputs** | None (CPU) | Off | irp-base, output of 01_sparse | 2 min | Packs everything the LLM needs into `qe_inputs.json` (3 MB) |
| 2 | **03_llm_expansion** | GPU T4 x2 (or Colab T4) | On | output of 03a_qe_inputs | 40-70 min (T4 x2), ~2 h (one GPU) | If Kaggle's GPU queue is stuck, run it on Colab (below) |
| 3 (optional) | **03b_llm_lora** | GPU T4 x2 (or Colab T4) | On | output of 03a_qe_inputs | 30-60 min | `LORA_MODE = "lora16"`. For the LoRA-vs-QLoRA comparison, run again with `"qlora4"` |
| 4 | **01_sparse** (re-run) | None (CPU) | On | irp-base, output of 03 (+ 03b) | 40-60 min | Adds `bm25+qe1/qe2/qe3(/qeft)` |
| 5 | **02b_dense** (re-run) | GPU T4 (10 min) or None (CPU, 30-60 min) | On | irp-base, output of 02a, output of 03 (+ 03b) | see left | Adds `bge+qe1/qe2/qe3(/qeft)` |
| 6 | **04_fusion_rerank** | GPU T4 x2 | On | irp-base, output of 01 (step 4 version), output of 02b (step 5 version) | 30-60 min | Fusions + cross-encoder scores. On CPU it works but takes many hours (ETA is printed; re-run with its own output attached to continue) |
| 7 (optional) | **04b_ce_finetune** | GPU T4 x2 | On | irp-base, output of 01, output of 04 | 30-60 min | Fine-tuned cross-encoder |
| 8 | **05_combine_router_eval** | None (CPU) | On | irp-base, outputs of 01, 02b, 03, 04 (+ 03b, 04b if run) | 30-60 min | All combinations, best fixed pipeline, router, final DL19/DL20 results |

After step 2, steps 3, 4 and 5 can run at the same time.

**Not TPU:** Kaggle's TPU option does not work for these notebooks (they use PyTorch on NVIDIA GPUs: CUDA,
fp16, bitsandbytes). Kaggle no longer offers the P100, so the GPU choices are T4 x2 on Kaggle or a T4 on Colab.

What to paste back after each step: the summary table printed at the end (and for 03/03b the sample outputs
printed in Part 2 / Part 4). For 05: the dev leaderboard top 25, the router table, the final DL table.

## Plan B if 03 cannot run at all
Skip 03, 03b and steps 4-5. Steps 6-8 still work with the pipelines we have (BM25, RM3, SPLADE, BGE, q2d
expansions, fusions, reranking). We lose "which prompt works best" (RQ2 then compares only GPT-3.5 query2doc vs none).

## Kaggle GPU stuck in the queue ("Cancelled" after waiting)
Try these in order:
1. **Check your quota:** kaggle.com → your profile picture → *Settings* (or the *Quota* line in the editor's right
   panel). GPU hours reset weekly; with 0 hours left GPU runs never start.
2. **Run interactively instead of committing:** in the editor, set the accelerator, then click **Run All**. The
   session starts as soon as a GPU is free. Keep the browser tab open until the last cell has finished. Then in
   the right panel open *Output → /kaggle/working*, download the result files (for 03: `qe/qwen3-4b.jsonl` and
   `results/03_expansion_summary.csv`) and make a dataset from them: **Create → New Dataset → upload both files →
   name `irp-qe`**. Attach **irp-qe** wherever this plan says "output of 03".
3. Try at a different time of day (queues are shortest around night/early morning in Europe/US time).
4. **Google Colab (free T4 GPU)**, for 03 and 03b only (they need just one small input file):
   1. Run step 1 (03a) on Kaggle and download `qe_inputs.json` from its *Output* tab.
   2. Upload `qe_inputs.json` to your Google Drive into a folder `irp_inputs`.
   3. colab.research.google.com → *File → Upload notebook* → `03_llm_expansion.ipynb`.
      *Runtime → Change runtime type → T4 GPU*.
   4. Insert a new code cell at the very top and run it:
      ```python
      from google.colab import drive
      drive.mount("/content/drive")
      import os
      os.environ["IRP_INPUT"] = "/content/drive/MyDrive/irp_inputs"
      os.environ["IRP_OUT"] = "/content/drive/MyDrive/irp_outputs"   # on Drive, so a disconnect loses nothing
      ```
   5. *Runtime → Run all*. Keep the tab open. If Colab disconnects, just run all again: finished queries are skipped.
   6. From Drive `irp_outputs`, download `qe/qwen3-4b.jsonl` and `results/03_expansion_summary.csv`, upload both to
      Kaggle as a dataset **irp-qe**, and attach **irp-qe** wherever this plan says "output of 03".
   (03b on Colab: same steps; upload its `qe/qwen3-4b-qeft.jsonl` and `results/03b_lora16_summary.json` to the
   same irp-qe dataset as a new version.)
