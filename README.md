**Kyle Zheng & Michael Cai · Neuro 120, Spring 2026 · Harvard University**

Code, trained networks, and analysis pipeline for our final project. The paper PDF is in this repo; this README is the short version.

## The question

Working memory has to survive interruption. We trained 18 recurrent neural networks on a delayed match-to-sample task, identical except for how often distractors appeared during the delay, and asked how the network's internal representation changes as distraction increases.

## The answer

We expected the memory representation to compress under stronger distraction. It didn't. The memory subspace stayed roughly the same size at every distractor level, and the network instead recruited additional dimensions of activity that carried distractor information in directions that didn't overlap with the memory directions. A clean-trial control showed the extra dimensions only appeared when distractors were actually present, and at the highest distractor level the recruitment partially reversed, suggesting a capacity limit. Both findings are consistent with biological precedents from primate cortex (Libby & Buschman 2021) and prefrontal cortex (Bartolo et al. 2020).

## Where the main code lives

The model and task definitions are the building blocks: `rnn_model.py` defines the continuous-time `VanillaRNN` class along with the helpers used by every downstream script (`TrialDataset`, `train_model`, `evaluate`, `extract_hidden_states`), and `tasks/poisson_dms.py` defines the custom Delayed Match-to-Sample task with Poisson-injected distractors that replaced our original NeuroGym dependency.

The full training and test pipeline runs in three phases through `experiments/`. `run_sweep.py` produces the Phase 1 baselines (random initialization, 100 epochs, lr 1e-3). `finetune_sweep.py` forks each baseline checkpoint into five copies, one per λ ∈ {2, 4, 6, 8, 10}, and fine-tunes them for 30 epochs at lr 3e-4. `matched_accuracy_sweep.py` continues that fine-tuning until each network reaches ≥ 95% decision accuracy on two consecutive epochs (cap at epoch 150). Each of these scripts also generates 500 validation trials per network and saves the first 50 trials' hidden-state arrays for downstream analysis. There is no separate test script: validation lives inside the training scripts via the `evaluate` helper.

## Running it

git clone https://github.com/MichaelCai0301/Neuro-RNN.git
cd Neuro-RNN
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy scikit-learn matplotlib

The 18 trained checkpoints in `experiments/checkpoints/` are the exact networks we analyzed in the paper, so you don't need to retrain anything to reproduce the figures. The main analysis scripts (`pc_grid_analysis.py`, `followup_analyses.py`) regenerate every figure in seconds to a couple of minutes on CPU. To retrain from scratch, run the three `experiments/` sweep scripts in order.

