import numpy as np
import time


#Vectorization 
#Q1: 考虑一个数组a = [1,2,3,4,5,6,7,8,9,10,11,12,13,14],如何生成一个数组c = [[1,2,3,4], [2,3,4,5], [3,4,5,6], ...,[11,12,13,14]]?
#not vectorized 
a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
c = []
for i in range(0, 11):
     b = a[i:i+4]
     c.append(b)
print(c)
#vectorized
a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
crow = np.arange(1,12)[:,np.newaxis]
ccol = np.arange(0,4)[:,np.newaxis].transpose()
c = crow + ccol
print(c)

#Q2: 思考一个任意的数组a，编写一个函数，该函数提取一个具有[3,3]的子部分，并以一个给定的元素为中心
#例如，给定5，把a以5为中心的[3,3]数组提取出来
#not vectorized
a = np.random.randint(0,50,(10,10))
print(a)
num = 10
for i in range(10):
    for j in range(10):
        if a[i,j] == num:
            b = a[i - 1:i + 2, j - 1:j + 2]
            print(b)

#vectorized
inx = np.where(a==num)
for i in range(0,len(inx[0])):
    b = a[ inx[0][i]-1:inx[0][i]+2 , inx[1][i]-1:inx[1][i]+2]
    print(b)


#Q3: 创建一个满足 Z[i,j] == Z[j,i]的二维数组
#wrong answer
Z = np.random.randint(0, 9, (5, 5))
print(Z)
for i in range(5):
    for j in range(5):
        Z[i, j] = Z[j, i]
print(Z)

#not vectorized
Z = np.random.randint(0, 9, (5, 5))
print(Z)
Z_new = np.zeros((5,5))
for i in range(5):
    for j in range(5):
        Z_new[i, j] = Z[j, i]
print(Z_new)
#vectorized
Z_new = Z.transpose()

#Q4:创建一个 10x10 的随机数组并找到它的最大值和最小值 
Z = np.random.randint(0, 50, (10, 10))
print(Z)
Y = []
for i in range(10):
    for j in range(10):
        Y.append(Z[i, j])
X = max(Y)
A = min(Y)
print(X, A)
#function
X=Z.max()
A=Z.min()

#Q5: 从 arr 中提取所有的奇数
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
a =[]
for ii in range(0,len(arr)):
    if arr[ii]%2:
        a.append(arr[ii])
#function
a=arr[arr%2==1]

#Q6: 将arr中的所有奇数替换为-1
#function
arr[arr%2==1]=-1
print(arr)
#注意！如果:
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
out = arr
out[out%2==1]=-1
print(arr)
#
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
out = arr+0
out[out%2==1]=-1
print(arr)

#Q7：将一维数组转换为2行的2维数组
#给定np.arange(10)：
# > array([ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
#希望：
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9]])
arr = np.arange(10)
out = arr.reshape(2,-1)
print(out)

#Q8: 垂直堆叠数组a和数组b
#给定：
a = np.arange(10).reshape(2,-1)
b = np.repeat(1, 10).reshape(2,-1)
#期望的输出：
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9],
# >        [1, 1, 1, 1, 1],
# >        [1, 1, 1, 1, 1]])
# Answers
# Method 1:
np.concatenate([a, b], axis=0)
# Method 2:
np.vstack([a, b])
# Method 3:
np.r_[a, b]
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9],
# >        [1, 1, 1, 1, 1],
# >        [1, 1, 1, 1, 1]])

#Q9：生成矩阵：array([1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
np.r_[np.repeat(a, 3), np.tile(a, 3)]
# > array([1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])

#Q10: 获取两个矩阵的并集和交集
a = np.array([1,2,3,2,3,4,3,4,5,6])
b = np.array([7,2,10,2,7,4,9,4,9,8])
np.intersect1d(a,b)
np.union1d(a,b)
np.setdiff1d(a,b)

#Q11: 从矩阵中提取范围内的所有数字
a = np.array([2, 6, 1, 9, 10, 3, 27])
# Method 1
index = np.where((a >= 5) & (a <= 10))
a[index]

# Method 2:
index = np.where(np.logical_and(a>=5, a<=10))
a[index]

# Method 3:
a[(a >= 5) & (a <= 10)]


#Q12：交换数组的1和2列
# Input
arr = np.arange(9).reshape(3,3)
arr

#Q13：反转二维数组的行
# Solution
arr[::-1]

# Solution
arr[:, [1,0,2]]
# > array([[1, 0, 2],
# >        [4, 3, 5],
# >        [7, 6, 8]])


#Q14：如何在numpy数组中只打印小数点后三位？
# Create the random array
rand_arr = np.random.random([5,3])
# Limit to 3 decimal places
np.set_printoptions(precision=3)
rand_arr[:4]



#Q****:vectorization的优势

#与Matlab交互读写
Dataset1 = loadmat('SST1993-2018.mat')
sst = Dataset1['var'][:]#OISST海表温度
xx = Dataset1['xx'][:]            #lon
yy = Dataset1['yy'][:]            #lat
time = np.linspace(1993+1/12,2019,num=312)
#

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
