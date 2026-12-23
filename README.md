# JEPA World Model

A minimal PyTorch reimplementation of [LeWorldModel](https://arxiv.org/abs/2603.19312), a latent world model learned end to end from pixels, trained here on [Push-T](https://huggingface.co/datasets/quentinll/lewm-pusht).

## Results on Push-T

| | |
|---|---|
| Success with CEM | 82.3 % of 600 tasks |
| Training episodes | 8000 |
| Parameters | 5.0 M |
| Image size | 64 px |
| Training time | 23 minutes on an L4 |

Figures: `notebooks/pusht.ipynb`.

## Install

```
pip install -e ".[pusht]"
```

(200 test episodes, 3 start frames each) ## Use

```
python scripts/train.py configs/pusht.yaml --overwrite                      # train the run again, saved in runs/pusht
python scripts/train.py configs/pusht.yaml name=small data.n_train=500      # change values without editing the file: saved in runs/small
python scripts/eval.py runs/pusht                                           # latent diagnostics and CEM planning, written to runs/pusht/metrics.json
python scripts/eval.py runs/pusht eval.mpc.cost=mean --name cost_mean       # other planning settings, written to runs/pusht/metrics_cost_mean.json
python -m pytest tests/                                                     # end-to-end check on fake data
```

## Files

```
configs/pusht.yaml
scripts/train.py
scripts/eval.py
notebooks/pusht.ipynb
runs/pusht/
jepa_wm/
  defaults.yaml
  config.py
  data.py
  models.py
  losses.py
  planners.py
  evaluation.py
  runs.py
  plots.py
tests/test_smoke.py
```

## License

MIT
