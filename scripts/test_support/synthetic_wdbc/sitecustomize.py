"""Use synthetic WDBC-shaped data during tests; never load locked records."""
import numpy as np
import sklearn.datasets
from sklearn.utils import Bunch

def synthetic_breast_cancer(*args, **kwargs):
    rng = np.random.default_rng(6301)
    return Bunch(data=rng.normal(size=(569, 30)),
                 target=np.array([0]*212+[1]*357),
                 target_names=np.array(["malignant", "benign"]),
                 feature_names=np.array([f"feature_{i}" for i in range(30)]))

sklearn.datasets.load_breast_cancer = synthetic_breast_cancer
