import numpy as np
p1 = np.random.rand(20000, 3)
p2 = np.random.rand(20000, 3)
dists = np.sqrt(((p1[:, None, :] - p2[None, :, :]) ** 2).sum(-1))
print(dists.shape)
