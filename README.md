# Torchmd for gaudis


# Installation instructions for torchmd
```
create -n torchmd python=3.10 pytorch -c conda-forge
conda activate torchmd
pip install "torchmd[full]" --extra-index-url https://download.pytorch.org/whl/cu126
```