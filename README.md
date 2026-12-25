# LiteLesionNet: code and results

Run names: `noprior` = LiteLesionNet (final model), `full` = with color prior, `lamnp` = LAM only, `eca_graph` = LGR only,
`base` = backbone, `eca_lam` = LAM + color prior without graph (extra run, not in the paper), `shuf05`, `mbv3s`, `mbv2` = baselines.
Suffix `_0/_1/_2` = seed.

1. `git clone https://github.com/spMohanty/PlantVillage-Dataset` and set the dataset path at the top of `prep.py` and `focus.py`.
2. `pip install torch torchvision scikit-learn opencv-python matplotlib scipy`
3. `mkdir -p runs fig && python prep.py` (cached images, leaf-disjoint split)
4. `python train.py noprior_0 noprior_1 noprior_2 base_0 ...` (list every name_seed you want)
5. `python ml.py; python analyze.py; python robust.py; python lat.py; python focus.py; python figs.py; python arch.py`

`runs/*.json` hold the training history and test scores of every run; `runs/noprior_*.pt` are the trained final models.
Folder `earlier_design` holds two seed-0 runs of the first graph design, replaced after validation.
