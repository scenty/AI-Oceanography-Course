# -*- coding: utf-8 -*-
"""
Created on Fri Dec  8 20:59:36 2023

@author: Yang
"""

import sys
path = 'E://Gary/matlab程序集/大创/卢文芳/画图包2.0/revision/'
sys.path.append(path)
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import math
import scipy.io as io
from matplotlib.font_manager import FontProperties

#%% density plot-Calculate histogram

def density_plot(data0, data1, bins = 120, figsize=(5, 7)):
    sigma = 10.0;  
    cmap='viridis'; 
    alpha = 1;
    s = 10
    fig, ax = plt.subplots(figsize=figsize)
    H,xe,ye = np.histogram2d(data0, data1, bins=bins)
    sH = ndimage.gaussian_filter(
        H,
        sigma=sigma,
        order=0,
        mode='constant',
        cval=0.0)
    H = H.T
    sH = sH.T if sH is not None else None
    Hind = np.ravel(H)
    xc = (xe[:-1] + xe[1:]) / 2.0   # x-axis bin centers
    yc = (ye[:-1] + ye[1:]) / 2.0   # y-axis bin centers
    xv, yv = np.meshgrid(xc, yc)
    x = np.ravel(xv)[Hind != 0]
    y = np.ravel(yv)[Hind != 0]
    z = np.ravel(H if sH is None else sH)[Hind != 0]
    z_norm = np.zeros(z.shape)
    # normalize z
    z_norm = [(zi-z.min())/(z.max()-z.min()) for i, zi in enumerate(z)]
    artist = ax.scatter(x, y, edgecolor='none', c=z_norm, cmap=cmap,
                        alpha=alpha, s=s)
    # set colorbar
    cbar = fig.colorbar(
        artist, orientation='horizontal',
        ticks = np.linspace(0,10,11)*0.1)
    font = FontProperties(
        family='Calibri',
        style='normal',
        variant='normal',
        weight='normal',
        stretch='normal',
        size=12)
    cbar.set_ticklabels([0,0.1,.2,.3,.4,.5,.6,.7,.8,.9,1], fontproperties = font)
    
    # set ticklabel
    axis_max = math.ceil(np.array([data0,data1]).max().astype(int)/10)*10
    axis_min = 0
    ax.spines['top'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.set_xlim(axis_min,axis_max); ax.set_ylim(axis_min,axis_max);
    x = np.linspace(axis_min,axis_max,11).astype(int);y = x.copy();
    font = FontProperties(
        family='Times New Roman',
        style='normal',
        variant='normal',
        weight='normal',
        stretch='normal',
        size=12)
    ax.set_xticks(x)
    ax.set_yticks(y)
    ax.set_xticklabels(x, fontproperties=font)
    ax.set_yticklabels(y, fontproperties=font)
    ax.grid('True')
    
    return fig, ax

# #%% load data

# f = io.loadmat(path+'glodap_nemo_combined.mat')
# wod_nemo = f.get('wod_nemo')
# wod_depth = f.get('wod_depth')
# wod_date= f.get('wod_date')

# NO_wod = wod_nemo[:,0]   # NO_wod.shape = (length(NO_wod),)
# NO_nemo = wod_nemo[:,1]  # NO_nemo.shape = (length(NO_wod),)

# # nonzero_indices = [i for i, num in enumerate(NO_wod) if num != 0]
# # NO_wod = np.array([NO_wod[i] for i in nonzero_indices], dtype = np.float64)
# # NO_nemo = np.array([NO_nemo[i] for i in nonzero_indices], dtype = np.float64)
# # wod_depth = np.array([wod_depth[i] for i in nonzero_indices], dtype = np.float64)

# date_indices = [i for i, year in enumerate(wod_date[:,0]) if year >= 2019]
# NO_wod = np.array([NO_wod[i] for i in date_indices], dtype = np.float64)
# NO_nemo = np.array([NO_nemo[i] for i in date_indices], dtype = np.float64)
# wod_depth = np.array([wod_depth[i] for i in date_indices], dtype = np.float64)

# # deplarge_indices = [i for i, z in enumerate(wod_depth) if z <= 200]
# # NO_wod = np.array([NO_wod[i] for i in deplarge_indices], dtype = np.float64)
# # NO_nemo = np.array([NO_nemo[i] for i in deplarge_indices], dtype = np.float64)
# # wod_depth = np.array([wod_depth[i] for i in deplarge_indices], dtype = np.float64)

# #%% pic-Density plot

# fig, ax = density_plot(NO_nemo, NO_wod)

# #%% Postprocessing

# # fit data
# coeffs_NO = np.polyfit(NO_nemo, NO_wod, 1)
# line_NO = f"y = {coeffs_NO[0]:.2f}x + {coeffs_NO[1]:.2f}"

# # print funciton
# print(line_NO)

# # plot fit-curve
# ax.plot(np.linspace(0, 50, 51), np.polyval(coeffs_NO, np.linspace(0, 50, 51)), linewidth = 3, color = 'r')
# ax.plot(np.linspace(0, 50, 51), np.linspace(0, 50, 51), linewidth = 3, color = 'b', linestyle = '--')

# # set label
# font = FontProperties(
    # family='Calibri',
    # style='normal',
    # variant='normal',
    # weight='bold',
    # stretch='normal',
    # size=17
# )

# plt.xlabel(r'$Nitrate_{GLODAP}$(umol/kg)', fontproperties = font)
# plt.ylabel(r'$Nitrate_{NEMO}$(umol/kg)', fontproperties = font)

# # add text
# if coeffs_NO[1] > 0:
    # linear_function = f"y = {coeffs_NO[0]:.2f}x + {coeffs_NO[1]:.2f}"
# else:
    # linear_function = f"y = {coeffs_NO[0]:.2f}x - {-1*coeffs_NO[1]:.2f}"
# ax.text(0.02, 0.98, linear_function, transform=ax.transAxes, 
        # verticalalignment='top', 
        # horizontalalignment='left', 
        # fontproperties = font, 
        # color = 'red')
# rmse = np.sqrt(np.mean(NO_wod - NO_nemo) ** 2)
# rmse_text = f"RMSE = {rmse:.4f} umol/kg"
# ax.text(0.02, 0.91, rmse_text, transform=ax.transAxes, 
        # verticalalignment='top', 
        # horizontalalignment='left', 
        # fontproperties = font, 
        # color = 'red')
# N_text = f"N = {NO_wod.shape[0]}"
# ax.text(0.02, 0.84, N_text, transform=ax.transAxes, 
        # verticalalignment='top', 
        # horizontalalignment='left', 
        # fontproperties = font, 
        # color = 'red')

# # set label
# font = FontProperties(
    # family='Calibri',
    # style='normal',
    # variant='normal',
    # weight='bold',
    # stretch='normal',
    # size=15
# )
# N_text = "Year:2019-2020"
# ax.text(0.63, 0.14, N_text, transform=ax.transAxes, 
        # verticalalignment='top', 
        # horizontalalignment='left', 
        # fontproperties = font, 
        # color = 'black')

# N_text = "Depth:0-680m"
# ax.text(0.65, 0.07, N_text, transform=ax.transAxes, 
        # verticalalignment='top', 
        # horizontalalignment='left', 
        # fontproperties = font, 
        # color = 'black')

# # 显示图像
# plt.show()