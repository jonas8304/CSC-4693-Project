# Federated learning + DP-SGD on pediatric chest X-rays

Code for our study of the PriMIA pipeline (Kaissis et al., 2021). It maps how the privacy budget ε and the number of hospitals K affect accuracy, and tests augmentation multiplicity (De et al., 2022). Built with PyTorch, Opacus (DP-SGD) and Flower (FedAvg + SecAgg+).

## Notebooks

| Notebook | Use |
|---|---|
| `FL_and_Priv_SGD_Analysis.ipynb` | The full experiment. Runs the grid ε ∈ {3, 6, 10, no DP} × K ∈ {1, 3, 5, 10} × M ∈ {1, 4} (32 runs), saves every run and model, and makes the figures and findings. Long: about 12 GPU-hours on a T4. Saved runs are skipped on rerun. |
| `FL_DP_Demo.ipynb` | A short live demo. Trains one model with settings from a form, then classifies random test X-rays. Reuses a model from the analysis sweep if one exists for those settings. |

## Running

**Google Colab (recommended).** Open a notebook in Colab, choose a GPU runtime, and select *Runtime → Run all*. The first cell installs pinned packages and restarts the runtime once; select *Run all* again.

**Locally.** Linux with an NVIDIA GPU is recommended (Flower's simulation uses Ray).
```
pip install -r requirements.txt
jupyter notebook
```

**Settings.** In the setup cell:
- `PROJECT_DIR` (default `primia_fl`): where the data, results and models go. Both notebooks should use the same folder.
- `USE_DRIVE` (Colab only): keeps the project folder in Google Drive so it survives the session.
- `SMOKE_TEST`: runs every cell on tiny fake data, as a quick check.

## Data

The notebooks download the data automatically on first run (about 1.2 GB). They fetch only the `data/` folder of the [PriMIA repository](https://github.com/gkaissis/PriMIA/tree/master/data): 5,163 training and 624 test pediatric chest X-rays in three classes (normal, bacterial pneumonia, viral pneumonia). The images are then preprocessed once and cached.

To download manually, copy that `data/` folder to `<PROJECT_DIR>/data`, so that it contains `train/` and `test/`:
```
git clone --depth 1 --filter=blob:none --sparse https://github.com/gkaissis/PriMIA.git
git -C PriMIA sparse-checkout set data
mkdir -p primia_fl && mv PriMIA/data primia_fl/data
```

The images come from Kermany et al. (2018), [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2), as curated by PriMIA. The dataset is licensed under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/).

## Project folder

```
primia_fl/
  data/      downloaded X-rays (train/, test/)
  cache/     preprocessed images (.pt), built once
  results/   fl_analysis_results.csv, figures, saved models
```

## References

- Kaissis et al., "End-to-end privacy preserving deep learning on multi-institutional medical imaging," *Nature Machine Intelligence*, 2021.
- De et al., "Unlocking high-accuracy differentially private image classification through scale," arXiv:2204.13650, 2022.
- Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, 2018.
