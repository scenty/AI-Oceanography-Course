import torch

from scipy.io import loadmat
from matplotlib.pyplot import *
import time 

#数组基础
#Q: 导入numpy
import numpy as np

#Q: 创建从0到9的一维数字数组
x = np.arange(10)

#Q: 创建二维数组，分别为[ [1,2,3], [4,5,6]]
x = np.array([[1, 2, 3], [4, 5, 6]], np.int32)

#Q: 查看数组的数据类型、维度数量、总元素数量
type(x)
x.dtype #datatype
x.ndim  #number of dimensions
x.size  #number of total elements

#Q: 对以下矩阵进行四种以上不同的切片操作
x = np.random.random(size=[100,100,20])
y = np.random.random(size=[100,100,20])
#切片操作
x[0,1]
x[:,1]
x[::1,0]
x[1::,1]
x[1]

#进行两种以上不同的平均操作
np.mean(x)
x.mean()
np.average(x)

#geo-mean
np.cumprod(x)
np.cumprod(x)[-1]
pow(np.cumprod(x)[-1],1/6)
#range
x.max()-x.min()
#variable coef
np.std(x)/x.mean()
#median
np.median(x)

#Q: 矩阵的转置transpose/高维转置
sst.shape
sst=np.transpose(sst,(2,1,0));print(sst.shape)
x=x.transpose()
sst=sst.transpose((2,1,0))

#Q：矩阵的变形reshape
sst=np.reshape(sst,[360*130, 312])
sst=sst.reshape([312, 130, 360])

#Q：矩阵的交换轴swapaxies
sst=sst.swapaxes(1,2)

#Q：矩阵扁平化flatten
sst=sst.flatten()

#Q：矩阵维度压缩squeeze
sst=sst.reshape([312, 1 ,130, 360])
sst=sst[:,:,:,np.newaxis,:]
sst=np.squeeze(sst,1)
sst=np.squeeze(sst)

#Q：矩阵拼接
np.concatenate((sst,sst),axis=2)

#
#Q: 使用numpy进行统计描述
arr1 = np.random.randint(1,10,10)
arr2 = np.random.randint(1,10,10)
print("arr1的平均数为:%s" %np.mean(arr1))
print("arr1的中位数为:%s" %np.median(arr1))
print("arr1的方差为:%s" %np.var(arr1))
print("arr1的标准差为:%s" %np.std(arr1))
print("arr1,arr的相关性矩阵为:%s" %np.cov(arr1,arr2))
print("arr1,arr的协方差矩阵为:%s" %np.corrcoef(arr1,arr2))

#Q: 将sst矩阵中大于20的元素变为nan
    
#Nan
sst[sst>20]=np.nan
mask=~np.isnan(np.sum(sst,axis=0))
