import numpy as np
import time


#Vectorization 
#Q1: 考虑一个数组a = [1,2,3,4,5,6,7,8,9,10,11,12,13,14],如何生成一个数组c = [[1,2,3,4], [2,3,4,5], [3,4,5,6], ...,[11,12,13,14]]?
#not vectorized 
#vectorized/function

#Q2: 思考一个任意的数组a，编写一个函数，该函数提取一个具有[3,3]的子部分，并以一个给定的元素为中心
#例如，给定5，把a以5为中心的[3,3]数组提取出来
#not vectorized
#vectorized/function


#Q3: 将二维数组Z进行翻转，实现 Z[i,j] = Z_new[j,i]
#wrong answer, why?
Z = np.random.randint(0, 9, (5, 5))
print(Z)
for i in range(5):
    for j in range(5):
        Z[i, j] = Z[j, i]
print(Z)
#not vectorized
#vectorized


#Q4:创建一个 10x10 的随机数组并找到它的最大值和最小值 

#Q5: 从 arr 中提取所有的奇数


#Q6: 将arr中的所有奇数替换为-1
#function
#注意！如果: out = arr + 0

#Q7：将一维数组转换为2行的2维数组
#给定np.arange(10)：
# > array([ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
#希望得到：
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9]])

#Q8: 垂直堆叠数组a和数组b
#给定：
#期望的输出：
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9],
# >        [1, 1, 1, 1, 1],
# >        [1, 1, 1, 1, 1]])
# Answers
# Method 1:
# Method 2:
# Method 3:

#Q9：生成矩阵：array([1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])

#Q10: 获取两个矩阵的并集和交集

#Q11: 从矩阵中提取范围内的所有数字
a = np.array([2, 6, 1, 9, 10, 3, 27])
# Method 1
# Method 2:
# Method 3:


#Q12：交换数组的1和2列
# Input
arr = np.arange(9).reshape(3,3)
# Solution


#Q13：反转二维数组的行

#Q14：如何在numpy数组中只打印小数点后三位？
# Create the random array
rand_arr = np.random.random([5,3])
# Limit to 3 decimal places
np.set_printoptions(precision=3)
rand_arr[:4]


#Q15: vectorization的优势

#vectorization 1
start=time.time()
for ii in range(sst.shape[0]):
    for jj in range(sst.shape[1]):
        for kk in range(sst.shape[2]):
            sst[ii][jj][kk]=sst[ii][jj][kk]+ii*jj*kk
print('Time: ',str(time.time()-start))

start=time.time()
I=np.arange(sst.shape[0])[:,np.newaxis,np.newaxis]
J=np.arange(sst.shape[1])[np.newaxis,:,np.newaxis]
K=np.arange(sst.shape[2])[np.newaxis,np.newaxis,:]
tmp=I*J*K
sst=sst+tmp
print('Time: ',str(time.time()-start))

#vectorization 2
# goal: find sst<15, if so, sst+=1
# Method 1: vectorize
# function to find the square
def find_square(x):
    if x < 15:
        return x
    else:
        return x+1
# passing an array to a vectorized function
start = time.time()
vectorized_function = np.vectorize(find_square)
result = vectorized_function(sst)
print('Time: ',str(time.time()-start))
print(result)
# vectorize() to vectorize the function find_square()
#Method 2: use mask to subset
start = time.time()
result=sst+0 ####!!!!!!
result[np.where(sst<15)]=result[np.where(sst<15)]+1
print('Time: ',str(time.time()-start))
