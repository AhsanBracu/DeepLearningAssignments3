


# old

import numpy as np
# Load debug data
debug_file = 'debug_info.npz'
load_data = np.load(debug_file)
X = load_data['X']
Fs = load_data['Fs']

# values from debug file
n = X.shape[1]    
f = Fs.shape[0]      
nf = Fs.shape[3]  
n_out = 32 // f   

#  32x32x3xn
X_ims = np.transpose(X.reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))

def slow_convolution(X_ims, Fs, f, nf, n):
    n_out = 32 // f
    conv_outputs = np.zeros((n_out, n_out, nf, n))

    for i in range(n):       
        for row in range(n_out): 
            for col in range(n_out):
                patch = X_ims[row*f:(row+1)*f, col*f:(col+1)*f, :, i]
                # loop over filters
                for k in range(nf): 
                    conv_outputs[row, col, k, i] = np.sum(
                        np.multiply(patch, Fs[:, :, :, k])
                    )

    return conv_outputs

conv_outputs = slow_convolution(X_ims, Fs, f, nf, n)

# Verify against debug file
expected = load_data['conv_outputs']
print("Max difference:", np.max(np.abs(conv_outputs - expected)))
print("Match:", np.allclose(conv_outputs, expected))


# Stage 2: Build MX 
n_p = n_out * n_out  

# Step 1: allocate MX
MX = np.zeros((n_p, f*f*3, n))

# Step 2: fill MX — extract each patch and put it as a row
for i in range(n):
    l = 0 
    for row in range(n_out):
        for col in range(n_out):  
            patch = X_ims[row*f:(row+1)*f, col*f:(col+1)*f, :, i]
            MX[l, :, i] = patch.reshape((f*f*3,), order='C')
            l += 1

# Step 3: flatten filters
Fs_flat = Fs.reshape((f*f*3, nf), order='C')

# Step 4: matrix multiply 
conv_outputs_mat = np.zeros((n_p, nf, n))
for i in range(n):
    conv_outputs_mat[:, :, i] = np.matmul(MX[:, :, i], Fs_flat)

# Verify against Stage 1
conv_outputs_flat = conv_outputs.reshape((n_p, nf, n), order='C')
print("Stage 2 match:", np.allclose(conv_outputs_mat, conv_outputs_flat))

# Stage 3: use np.einsum
conv_outputs_mat = np.einsum('ijn, jl -> iln', MX, Fs_flat, optimize=True)

print("Stage 3 match:", np.allclose(conv_outputs_mat, conv_outputs_flat))

# foroward pass 
# Load network parameters
W1 = load_data['W1'] 
W2 = load_data['W2']   
b1 = load_data['b1']   
b2 = load_data['b2']  

def forward_pass(MX, Fs_flat, W1, W2, b1, b2, n_p, nf, n):
    conv_outputs_mat = np.einsum('ijn, jl -> iln', MX, Fs_flat, optimize=True)

    conv_flat = np.fmax(conv_outputs_mat.reshape((n_p*nf, n), order='C'), 0)
    # reLU activation
    s1 = W1 @ conv_flat + b1  
    X1 = np.maximum(0, s1)     

    s = W2 @ X1 + b2        

    #softmax
    exp_s = np.exp(s - np.max(s, axis=0)) 
    P = exp_s / np.sum(exp_s, axis=0)     

    return conv_flat, X1, P

# Run forward pass
conv_flat, X1, P = forward_pass(MX, Fs_flat, W1, W2, b1, b2, n_p, nf, n)

# Verify against debug file
print("conv_flat match:", np.allclose(conv_flat, load_data['conv_flat']))
print("X1 match:", np.allclose(X1, load_data['X1']))
print("P match:", np.allclose(P, load_data['P']))


# backward pass

Y = load_data['Y'] 
def backward_pass(MX, Fs_flat, W1, W2, conv_flat, X1, P, Y, n_p, nf, n):
    G = -(Y - P)

    #gradient
    grad_W2 = (1/n) * G @ X1.T  
    grad_b2 = (1/n) * np.sum(G, axis=1, keepdims=True) 
    G = W2.T @ G                         
    G = G * (X1 > 0)                   

    grad_W1 = (1/n) * G @ conv_flat.T   
    grad_b1 = (1/n) * np.sum(G, axis=1, keepdims=True) 

    # Step 5
    G_batch = W1.T @ G                 

    G_batch = G_batch * (conv_flat > 0) 

    GG = G_batch.reshape((n_p, nf, n), order='C')  
    MXt = np.transpose(MX, (1, 0, 2))   
    grad_Fs_flat = np.einsum('ijn, jln -> il', MXt, GG, optimize=True)
    grad_Fs_flat = (1/n) * grad_Fs_flat  

    return grad_W1, grad_b1, grad_W2, grad_b2, grad_Fs_flat

# Run backward pass
grad_W1, grad_b1, grad_W2, grad_b2, grad_Fs_flat = backward_pass(
    MX, Fs_flat, W1, W2, conv_flat, X1, P, Y, n_p, nf, n
)

# Verify against debug file
print("grad_Fs_flat match:", np.allclose(grad_Fs_flat, load_data['grad_Fs_flat']))