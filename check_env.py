import sys
import torch
import torch_geometric
import torchdiffeq
import torch_scatter
import torch_sparse
import numpy
import scipy
import pandas
import matplotlib
import networkx
import sklearn

print("===== GREAD Environment Check =====")

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch Geometric:", torch_geometric.__version__)
print("TorchDiffEq:", torchdiffeq.__version__)
print("Torch Scatter:", torch_scatter.__version__)
print("Torch Sparse:", torch_sparse.__version__)
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("Pandas:", pandas.__version__)
print("Matplotlib:", matplotlib.__version__)
print("NetworkX:", networkx.__version__)
print("Scikit-learn:", sklearn.__version__)

print("CUDA available:", torch.cuda.is_available())

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

print("===== Environment OK =====")