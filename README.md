# Human_Reactive: Forecast-Conditioned Social Navigation with Human Parameter Inference

This repository contains a lightweight crowd simulation and planning stack with three core components.

The robot planner maintains a probability distribution over a local hexagonal lattice around the robot and updates that distribution with an entropy-regularized (KL-regularized) mirror descent update conditioned on predicted crowd motion and inferred human parameters. The robot then samples short-horizon trajectories from the lattice distribution and executes the first step.

The crowd simulator is based on ORCA/RVO2 (Python bindings) and supports per-agent behavioral parameters and optional group behavior.

The predictor interface wraps Trajectron++ (via NVIDIA's updated implementation) and uses `trajdata` to represent observations as `AgentBatch` inputs.


## Installation

The codebase utilize Python 3.9 and a working PyTorch installation. If you plan to use NVIDIA's Trajectron++ implementation (`adaptive-prediction`) and `trajdata`

### Create an environment

```bash
conda create -n human_reactive python=3.9 -y
conda activate human_reactive
```

### Core Python packages

```bash
pip install numpy scipy pandas matplotlib gym torch
```

Additional packages used by the scripts include `tqdm`, `pyyaml`, and `h5py` (commonly pulled in by `trajdata` and the predictor stack):

```bash
pip install tqdm pyyaml h5py
```

### Trajectron++ (NVIDIA updated codebase)

This repository expects the `trajectron` Python package layout used by NVIDIA's updated Trajectron++ implementation:

```bash
git clone --recurse-submodules https://github.com/NVlabs/adaptive-prediction.git
cd adaptive-prediction

conda activate human_reactive
pip install -r requirements.txt
pip install --no-dependencies l5kit==1.5.0

# Install trajdata (submodule) and trajectron (this repo) in editable mode
cd unified-av-data-loader
pip install -e .
cd ..
pip install -e .
```

### trajdata (datasets and devkits)

Install `trajdata` via pip:

```bash
pip install trajdata
```

If you need dataset-specific devkits and dependencies, install the corresponding extras. Examples:

```bash
pip install "trajdata[nusc]"
pip install "trajdata[waymo]"
pip install "trajdata[interaction]"
```

Then download the raw datasets and follow `trajdata`'s dataset folder structure requirements.

### Build Python RVO2 bindings

The simulator imports `rvo2` and uses `rvo2.PyRVOSimulator`. A common approach is to build the Cython-based bindings from `Python-RVO2`:

```bash
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2

# System prerequisites: CMake toolchain + a C++ compiler
pip install -r requirements.txt
python setup.py build
python setup.py install
```

If you prefer an in-place build:

```bash
python setup.py build_ext --inplace
```

Confirm the installation:

```bash
python -c "import rvo2; print(rvo2.PyRVOSimulator)"
```

## Quickstart

### Closed-loop simulation (robot plus prediction plus parameter inference)

```bash
python run_simulator.py --param_source assumed
```

`--param_source` controls how human parameters are provided.

`truth` uses `agent_parameters.py`. `assumed` uses the learned parameter predictor (`human_param_predictor.py`). `fixed` uses fixed parameters (requires `fix_human_parameter.py` if present in your local tree).

Note: `run_simulator.py` sets `visualization=False` by default. If you want live visualization, enable it in the script (or add a CLI flag).

### ORCA baseline

```bash
python orca_simulation.py --param_source truth
```

## Dataset generation and parameter inference

### Generate trajectory logs

Run a human-only simulation and save trajectory logs:

```bash
python base_simulation.py
```

By default, logs are written to:

`simulation_result/trajectory_logs_run<k>/trajectory_log.csv`  
`simulation_result/trajectory_logs_run<k>/trajectory_log_parameter.txt`

### Build the training dataset cache

```bash
python data_processing.py
```

This will create (or reuse) cached tensors in `dataset/`.

### Train the inference network

`Human_Parameter_Inference_Train.py` is configured via an in-script `cfg` dictionary. Update `cfg["base_dir"]` to point to your `simulation_result/` directory, then run:

```bash
python Human_Parameter_Inference_Train.py
```

The training script saves the best checkpoint as `best_model_6d.pth`.

### Evaluate and plot

```bash
python LSTM_Model_eval.py
```

## Figures

The following figures are included in `Figure//`.

<table>
  <tr>
    <td align="center">
      <img src="Figure//simulation.png" width="180"><br>
      <sub>(a) Robot and human predictions</sub>
    </td>
    <td align="center">
      <img src="Figure//update_1.png" width="180"><br>
      <sub>(b) Belief after 5 updates</sub>
    </td>
    <td align="center">
      <img src="Figure//update_2.png" width="180"><br>
      <sub>(c) Belief after 10 updates</sub>
    </td>
    <td align="center">
      <img src="Figure//update_3.png" width="180"><br>
      <sub>(d) Belief after 20 updates</sub>
    </td>
    <td align="center">
      <img src="Figure//update_4.png" width="180"><br>
      <sub>(e) Belief after 30 updates</sub>
    </td>
  </tr>
</table>

**Evolution of the robot belief over the hexagonal lattice.** Panel (a) shows the robot with human trajectory predictions and contour levels. Panels (b) through (e) show the probability mass function P(point) after 5, 10, 20, and 30 update iterations.

<p align="center">
  <img src="Figure//error.png" width="900"><br>
  <sub><b>Error distribution per parameter.</b> Box plots of (prediction minus ground truth) for each inferred parameter.</sub>
</p>

<p align="center">
  <img src="Figure//path_vis.png" width="650"><br>
  <sub><b>Robot and human trajectories.</b> Representative rollout showing the robot path and multiple human trajectories over the environment.</sub>
</p>

## Citation

If you use this repository in academic work, please cite the accompanying paper and relevant upstream projects (Trajectron++, trajdata, and RVO2/ORCA).