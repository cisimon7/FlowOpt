# <b>[Flow-Opt: Scalable Centralized Multi-Robot Trajectory Optimization with Flow Matching and Differentiable Optimization](https://ieeexplore.ieee.org/document/11536043)</b>

## <b>Setup</b>

This project was developed with Python 3.10.18. You can create a Conda environment with any name; the example below uses `flowopt`.

```bash
conda create -n flowopt python=3.10.18
conda activate flowopt
pip install -r requirements.txt
```

## <b>Data and Pretrained Weights</b>

The `datasets/data/` and `weights/` directories are not included in this repository.
Download the zipped data and weights from:

https://owncloud.ut.ee/owncloud/s/89QeiYzsFkeGDqC

Unzip the archive into the repository root so that the resulting directory structure is:

```text
FlowOpt/
|-- datasets/
|   `-- data/
`-- weights/
```

After extraction, the notebooks and test scripts should be able to find the dataset files under `datasets/data/` and the model weights under `weights/`.

## <b>Generating Trajectories</b>

Once the environment is installed and the data and weights have been extracted, run the notebooks in the `test/` directory to generate trajectories:

- `test/FiT_Agents_jax_16_test.ipynb`: 2D trajectories for 16 agents
- `test/FiT_Agents_jax_32_test.ipynb`: 2D trajectories for 32 agents
- `test/FiT_Agents_jax_16_3D_test.ipynb`: 3D trajectories for 16 agents
- `test/FiT_Agents_jax_32_3D_test.ipynb`: 3D trajectories for 32 agents


## <b>Visualization of Results</b>
<!-- 16 agents 2D comparison -->
### 1. <b>Comparison with "[Multi-Robot Motion Planning with Diffusion Models (MMD)](https://multi-robot-diffusion.github.io/)" and Ours</b>

<img src="./results/animations/mmd_comparison_8.gif" width="600"/> \
<img src="./results/animations/mmd_comparison_16.gif" width="600"/>

<!-- 32 agents 3D comparison -->
### 2. <b>Comparison with "[Efficient Multi-Agent Trajectory Planning with Feasibility Guarantee using Relative Bernstein Polynomial (A)](https://arxiv.org/abs/1909.10219)" and Ours </b>

<img src="./results/animations/cplex_comparison_16.gif" width="600"/> \
<img src="./results/animations/cplex_comparison_32.gif" width="600"/> 

<!-- 16 agents 2D obstacles -->
### 3. <b>Observed Diversity in avoiding obstacles</b>

<img src="./results/animations/diversity16_0.gif" width="600"/> \
<img src="./results/animations/diversity16_1.gif" width="600"/>
