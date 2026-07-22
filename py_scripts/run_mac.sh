#!/bin/bash

eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate KPNQS

for i in {1..4}; do
    python main_H2.py --mol-name H2_$i --active-orbitals $((2 * i)) --active-electrons $((2 * i)) --retrain-nqs --methods MKCT MKCT-NQS FCI > H2_$i.out 2>&1 
done

conda deactivate
conda deactivate


