#!/bin/bash
#SBATCH -t 18:00:00
#SBATCH -N 1
#SBATCH --mem=20G
#SBATCH --ntasks-per-node=2
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --job-name=ddpm_linear
#SBATCH --mail-user=sueminl@umd.edu
#SBATCH --mail-type=START,END,FAIL

#module load pytorch
#source conda activate venv
#source $HOME/scratch/miniconda3/envs/venv/bin#/activate
#source $MAMBA_ROOT_PREFIX/etc/profile.d/micromamba.sh
#micromamba activate thermomaps
python GC_original_time.py
