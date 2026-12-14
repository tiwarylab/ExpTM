#!/usr/bin/env python
# coding: utf-8
import os
from os import system
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from data.trajectory import EnsembleTrajectory, MultiEnsembleTrajectory
from data.dataset import MultiEnsembleDataset
from data.generic import Summary

from tm.core.prior import GlobalEquilibriumHarmonicPrior, UnitNormalPrior
from tm.core.backbone import ConvBackbone
from tm.core.diffusion_model import DiffusionTrainer, SteeredDiffusionSampler
from tm.core.diffusion_process import VPDiffusion
from tm.architectures.unet_2d_mid_attn import Unet2D
#from tm.architectures.UNet2D_pbc import Unet2D
from tm.core.loader import Loader

import time

HighT_chem = high_T_data =  np.load('data/'+ 'HighMuT7' +'.npy')
LowT_chem = low_T_data =  np.load('data/'+ 'LowMuT7' +'.npy')

chemical_potential = [-4,4]

high_T_data =  np.load('data/'+ 'HighMuT7' +'.npy')
low_T_data =  np.load('data/'+ 'LowMuT7' +'.npy')


def rescale_training_data(low_T_data,high_T_data):
    # rescale the traning data
    # let low T to be the minimum and everything to be -1
    # let high T to be the maximum and everything to be 1

    low_T_data[:,1,:,:] = -4
    high_T_data[:,1,:,:] = 4
    result = np.concatenate((low_T_data,high_T_data))
    return result

def chemicalP_conversion(chemical_potential, mu):
    # convert the selected temperature T into a number between [-1,1]

    lowT, highT = min(chemical_potential), max(chemical_potential)

    ratio = 2/(highT-lowT)
    highT*=ratio

    return (mu*ratio)+1-highT


# Rescale and concatenate the data
training_rescaled = rescale_training_data(low_T_data, high_T_data)

# Add a temperature channel with a value of 1
temperature_channel = np.ones((training_rescaled.shape[0], 1, training_rescaled.shape[2], training_rescaled.shape[3]))
expanded_training_data = np.concatenate((training_rescaled, temperature_channel), axis=1)

print(expanded_training_data.shape)  # This should print (20000, 3, 20, 20)


# Initialize pressure values
pressure = np.array([-1.0, 1.0])
pressure_list = np.ones(HighT_chem.shape[0]*2)
temperature_list = 1 * np.ones(HighT_chem.shape[0]*2)

for i in range(2):
    pressure_list[HighT_chem.shape[0] * i:HighT_chem.shape[0] * (i + 1)] = pressure[i]

# Expand the data to include channels for temperature and pressure
expanded_data_final = np.zeros((expanded_training_data.shape[0], 3, expanded_training_data.shape[2], expanded_training_data.shape[3]))

# Copy the original expanded data
expanded_data_final[:, :3, :, :] = expanded_training_data

# Set the 4th channel to 400 (temperature)
expanded_data_final[:, 1, :, :] = 5

# Set the 5th channel to the pressure values
expanded_data_final[:, 2, :, :] = pressure_list[:, np.newaxis, np.newaxis]


# Create trajectory dictionary
trajectoryP = {'coordinate': [], 'state_variables': [], 'state_variables_P': []}
trajectoryP['coordinate'] = expanded_data_final[:, :3, :, :]
trajectoryP['state_variables_P'] = pressure_list
trajectoryP['state_variables'] = temperature_list*5

print(expanded_data_final.shape)  # This should print (20000, 3, 20, 20)



train_loader = Loader(data=trajectoryP['coordinate'], pressures =trajectoryP['state_variables_P'][:,None] , temperatures=trajectoryP['state_variables'][:,None],control_dims=(1,3))#, **TMLoader_kwargs)
prior = GlobalEquilibriumHarmonicPrior(shape=train_loader.data.shape, channels_info={"coordinate": [0], "fluctuation": [1], "mean": [2]})
model = Unet2D(dim=32, dim_mults=(1,2,4), resnet_block_groups=8, channels=3)


backbone = ConvBackbone(model=model,
                        data_shape=train_loader.data_dim,target_shape=32,num_dims=4,lr=1e-3,eval_mode="train",self_condition=True)

diffusion = VPDiffusion(num_diffusion_timesteps=100)




trainer = DiffusionTrainer(diffusion,backbone,train_loader,prior,
                           model_dir="thermomaps-root/models", # save models every epoch
                           pred_type="noise", # set to "noise" or "x0"
#                            test_loader=test_loader # optional
)

start = time.time()

trainer.train(5, loss_type="smooth_l1", batch_size=64)

end = time.time()     # ---------------- END TIMER ----------------

print(f"Total training time = {end - start:.3f} seconds")

# *********************************************************************************
#                               Sampling
# *********************************************************************************
sampler = SteeredDiffusionSampler(diffusion,
                                  backbone,
                                  train_loader,
                                  prior,
                                  pred_type='noise', # must be the same as in DiffusionTrainer
                                  )


num_samp = 1
samples = sampler.sample_loop(num_samples=num_samp, batch_size=16, pressure=0 , temperature=5)



def round_lattice(array):
    # sample data extracted from lattice is not a binary number
    # So, we need to convert all the lattice element to 1 or -1
    #
    mean_val = array.mean()
    array = np.array(array)

    #report error if the input is not 2D or not the same length
    if array.ndim != 2:
        raise ValueError("Input must be a 2D array.")
    if len(set(len(row) for row in array)) != 1:
        raise ValueError("All rows of the array must have the same size.")

    i,j = array.shape
    result = np.zeros((i,j))
    for ii in range(i):
        for jj in range(j):
            if array[ii,jj]<0: result[ii,jj] =0
            else: result[ii,jj] = 1
    return result


temp = 2
pres_range = [-2.5,0,2.5]


samples_low_chem = sampler.sample_loop(num_samples=num_samp, batch_size=16, pressure=pres_range[0]  , temperature=temp)
samples_mid_chem = sampler.sample_loop(num_samples=num_samp, batch_size=16, pressure=pres_range[1] , temperature=temp)
samples_high_chem = sampler.sample_loop(num_samples=num_samp, batch_size=16, pressure=pres_range[2] , temperature=temp)



samples_low_chem = samples_low_chem.numpy()
samples_mid_chem = samples_mid_chem.numpy()
samples_high_chem = samples_high_chem.numpy()


print(samples_low_chem[:,-1,:,:].mean())
print(samples_mid_chem[:,-1,:,:].mean())
print(samples_high_chem[:,-1,:,:].mean())


lattice = samples_low_chem[0,0,:,:]
lattice = round_lattice(lattice)

plt.subplot(1,3,1)
plt.imshow(lattice,vmin=0, vmax=1)
# plt.colorbar()

lattice = samples_mid_chem[0,0,:,:]
lattice = round_lattice(lattice)
plt.subplot(1,3,2)
plt.imshow(lattice,vmin=0, vmax=1)
# plt.colorbar()

lattice = samples_high_chem[0,0,:,:]
lattice = round_lattice(lattice)
plt.subplot(1,3,3)
plt.imshow(lattice,vmin=0, vmax=1)
# plt.colorbar()


# Define temperature and pressure ranges
number_sample = 25
temperature_range = np.linspace(2, 40, number_sample)
pressure_range = np.linspace(-2, 2, number_sample)

# Initialize 2D array to store GC densities
GC_density_heatmap = np.zeros((len(temperature_range), len(pressure_range)))

num_samp = 100



start = time.time()   
# Generate GC densities for each temperature and pressure combination
for i, temp in enumerate(temperature_range):
    for j, pres in enumerate(pressure_range):
        samples = sampler.sample_loop(num_samples=num_samp , batch_size=16, pressure=pres, temperature=temp)
        lattices = samples.cpu()[:, 0, :, :] 
        
        GC_density_avg = []
        for lattice in lattices:
            lattice = round_lattice(lattice)  # Apply round_lattice to each 2D sample
            density_i = np.sum(lattice) / np.prod(lattice.shape)
            GC_density_avg.append(density_i)
        GC_density_heatmap[i, j] = np.mean(GC_density_avg)


end = time.time()     # ---------------- END TIMER ----------------

print(f"Total runtime = {end - start:.3f} seconds")

# np.save('data/GC_density_heatmap.npy', GC_density_heatmap)
plt.figure(figsize=(8, 6))
plt.imshow(GC_density_heatmap,vmax=1,vmin=0, aspect='auto', origin='lower', extent=[pressure_range.min(), pressure_range.max(), temperature_range.min(), temperature_range.max()], cmap='viridis')
plt.colorbar().set_label(label=r'Density of particle ($\rho$) ', size=15)
plt.xlabel(r'Chemical potential ($\mu$) ')
plt.ylabel('Temperature (T)')
plt.savefig('plots/GC_density_heatmap.pdf', format='pdf')


