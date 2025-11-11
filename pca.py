import numpy as np 
def pca(data: np.ndarray, k: int) -> np.ndarray:

    mean_data = np.mean(data,axis=0)
    std_data = np.std(data,axis=0)
    data_stand = (data-mean_data)/std_data
    cov_mat = np.cov(data_stand,rowvar=False)
    eigenvals, eigenvectors = np.linalg.eig(cov_mat)

    indices_descending = np.argsort(eigenvals)[::-1]
    eigenvals_descending = eigenvals[indices_descending]
    eigenvectors_descending = eigenvectors[:,indices_descending]


    principal_components = eigenvectors_descending[:,:k]


	return np.round(principal_components, 4)
