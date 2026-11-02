# Can a Drone Learn Where to Look? Deep RL for Drone Search-and-Rescue

Master's project for the Deep Learning & Reinforcement Learning course.

A CNN detects people in real aerial wilderness photos (HERIDAL), and a reinforcement learning agent (MaskablePPO, compared with REINFORCE) learns which grid cell a search drone should inspect next under a fixed budget. It is compared with the lawnmower sweep rescue teams fly today, plus random, greedy-overview and oracle search.

> Status: planning. See [`PLAN.md`](PLAN.md) for research questions, protocol and schedule.

## Quickstart (to be filled in)

**Colab:** open [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb) and run all cells. Needs a read-only GitHub token saved as the Colab secret `GH_TOKEN`; the HERIDAL zip is cached on Google Drive.

```bash
pip install -r requirements.txt
# data download, detector training, RL training and evaluation commands will go here
```

## Dataset

HERIDAL, keras-retinanet PASCAL VOC copy on Zenodo (<https://zenodo.org/records/5662351>, CC BY 3.0). Cite:

> D. Božić-Štulić, Ž. Marušić, S. Gotovac. *Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions.* International Journal of Computer Vision, 2019.
