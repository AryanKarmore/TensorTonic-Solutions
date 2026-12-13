**GELU (Gaussian Error Linear Unit)**

Formula:

\[ f(x)=x\Phi(x) \]

where \(\Phi(x)\) is the CDF of the standard normal distribution.
### **1. Exact GELU implementation**

```
import numpy as npimport mathdef gelu(x):    x = np.asarray(x, dtype=float)    erf = np.vectorize(math.erf)    return 0.5 * x * (1 + erf(x / np.sqrt(2)))
```
### **2. Approximate GELU (commonly used in deep learning)**

\[ f(x)=0.5x\left(1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)\right) \]

```
import numpy as npdef gelu(x):    x = np.asarray(x, dtype=float)    return 0.5 * x * (1 + np.tanh(        np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)    ))
```
### **3. If using PyTorch**

```
import torch.nn.functional as Foutput = F.gelu(x)
```

**Interview tip:** Remember the approximate GELU formula. It's widely used in Transformer architectures, including BERT and GPT.

Exact GELU uses the Gaussian CDF; approximate GELU uses `tanh`. 🚀