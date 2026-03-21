import numpy as np
gt = np.load('/Users/sharo2/Downloads/projects/cia/CIA_npy/landsat/LAN_2002_117_27apr.npy')
print(gt.shape)
print(gt.min(), gt.max(), gt.mean())