#!/bin/bash

eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate KPNQS

for i in {1..2}; do
    python main.py --mol-name H2_$i --active-orbitals $((2 * i)) --active-electrons $((2 * i)) --methods MKCT MKCT-NQS FCI MKCT-NQS-ELPH > H2_$i.out 2>&1 
done

conda deactivate
conda deactivate


