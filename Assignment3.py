import numpy as np

def load_cifar_batch(filename):
    import pickle
    with open(filename, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    X = batch[b'data'].T.astype(np.float32)
    y = np.array(batch[b'labels'])
    Y = np.zeros((10, X.shape[1]), dtype=np.float32)
    Y[y, np.arange(X.shape[1])] = 1
    return X, Y, y

def normalize(X_train, X_val, X_test):
    mean = np.mean(X_train, axis=1, keepdims=True)
    std  = np.std(X_train,  axis=1, keepdims=True)
    return (X_train-mean)/std, (X_val-mean)/std, (X_test-mean)/std

def images_to_MX(X_flat, f):
    n     = X_flat.shape[1]
    n_out = 32 // f
    n_p   = n_out * n_out
    X_ims = np.transpose(X_flat.reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    MX = np.zeros((n_p, f*f*3, n), dtype=np.float32)
    for i in range(n):
        l = 0
        for row in range(n_out):
            for col in range(n_out):
                patch = X_ims[row*f:(row+1)*f, col*f:(col+1)*f, :, i]
                MX[l, :, i] = patch.reshape((f*f*3,), order='C')
                l += 1
    return MX

def initialize_network(f, nf, nh, n_p):
    d0 = n_p * nf
    params = {
        'Fs': np.random.randn(f*f*3, nf).astype(np.float32) * np.sqrt(2/(f*f*3)),
        'bf': np.zeros((nf, 1), dtype=np.float32),
        'W1': np.random.randn(nh, d0).astype(np.float32) * np.sqrt(2/d0),
        'b1': np.zeros((nh, 1), dtype=np.float32),
        'W2': np.random.randn(10, nh).astype(np.float32) * np.sqrt(2/nh),
        'b2': np.zeros((10, 1), dtype=np.float32),
    }
    return params

def forward_pass(MX, params, n_p, nf, n):
    Fs = params['Fs']
    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']

    conv_out  = np.einsum('ijn, jl -> iln', MX, Fs, optimize=True)

    # without bf
   # conv_flat = np.fmax(conv_out.reshape((n_p*nf, n), order='C'), 0)
    # with bf
    bf_expanded = np.tile(params['bf'].flatten(), n_p).reshape(n_p*nf, 1)
    conv_flat = np.fmax(conv_out.reshape((n_p*nf, n), order='C') + bf_expanded, 0)

    s1 = W1 @ conv_flat + b1
    X1 = np.maximum(0, s1)        # reLU activation

    s     = W2 @ X1 + b2
    exp_s = np.exp(s - np.max(s, axis=0))
    P     = exp_s / np.sum(exp_s, axis=0)    # softmax

    return conv_flat, X1, P

def backward_pass(MX, params, conv_flat, X1, P, Y, n_p, nf, n, lam):
    W1 = params['W1']
    W2 = params['W2']
    Fs = params['Fs']

    G = -(Y - P)

    # without regularization
    # grad_W2 = (1/n) * G @ X1.T
    # with regularization
    grad_W2 = (1/n) * G @ X1.T + 2*lam*W2

    grad_b2 = (1/n) * np.sum(G, axis=1, keepdims=True)

    G = W2.T @ G
    G = G * (X1 > 0)

    # without regularization
    #grad_W1 = (1/n) * G @ conv_flat.T
    #with regularization
    grad_W1 = (1/n) * G @ conv_flat.T + 2*lam*W1

    grad_b1 = (1/n) * np.sum(G, axis=1, keepdims=True)

    G_batch = W1.T @ G
    G_batch = G_batch * (conv_flat > 0)

    GG      = G_batch.reshape((n_p, nf, n), order='C')
    MXt     = np.transpose(MX, (1, 0, 2))

    #without regularization
    #grad_Fs = (1/n) * np.einsum('ijn, jln -> il', MXt, GG, optimize=True)
    #with regularization
    grad_Fs = (1/n) * np.einsum('ijn, jln -> il', MXt, GG, optimize=True) + 2*lam*Fs
    G_batch_3d = G_batch.reshape((n_p, nf, n), order='C')
    grad_bf = (1/n) * np.sum(G_batch_3d, axis=(0, 2), keepdims=False).reshape(nf, 1)
    return {'Fs': grad_Fs,
            'W1': grad_W1, 'b1': grad_b1,
            'W2': grad_W2, 'b2': grad_b2, 'bf': grad_bf}

# debug check
load_data = np.load('debug_info.npz')
X  = load_data['X']
Fs = load_data['Fs']
n     = X.shape[1]
f     = Fs.shape[0]
nf    = Fs.shape[3]
n_out = 32 // f
n_p   = n_out * n_out

MX = images_to_MX(X, f)

params = {
    'Fs': Fs.reshape((f*f*3, nf), order='C').astype(np.float32),
    'bf': np.zeros((nf, 1), dtype=np.float32),
    'W1': load_data['W1'].astype(np.float32),
    'b1': load_data['b1'].astype(np.float32),
    'W2': load_data['W2'].astype(np.float32),
    'b2': load_data['b2'].astype(np.float32),
}

conv_flat, X1, P = forward_pass(MX, params, n_p, nf, n)
print("conv_flat match:", np.allclose(conv_flat, load_data['conv_flat'], atol=1e-5))
print("X1 match:",        np.allclose(X1,        load_data['X1'],        atol=1e-5))
print("P match:",         np.allclose(P,          load_data['P'],         atol=1e-5))

Y     = load_data['Y']
grads = backward_pass(MX, params, conv_flat, X1, P, Y, n_p, nf, n, lam=0)
print("grad_Fs match:",   np.allclose(grads['Fs'], load_data['grad_Fs_flat'], atol=1e-5))


import torch

def compute_grads_torch(MX, params, Y, n_p, nf, n, lam=0):
    Fs = torch.tensor(params['Fs'], dtype=torch.float64, requires_grad=True)
    W1 = torch.tensor(params['W1'], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor(params['b1'], dtype=torch.float64, requires_grad=True)
    W2 = torch.tensor(params['W2'], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor(params['b2'], dtype=torch.float64, requires_grad=True)
    MX_t = torch.tensor(MX, dtype=torch.float64)
    Y_t  = torch.tensor(Y,  dtype=torch.float64)

    # conv via for loop
    conv_out = torch.zeros((n_p, nf, n), dtype=torch.float64)
    for i in range(n):
        conv_out[:, :, i] = MX_t[:, :, i] @ Fs

    # without bf
    #conv_flat = torch.clamp(conv_out.reshape(n_p*nf, n), min=0)

    #wit bf
    bf = torch.tensor(params['bf'], dtype=torch.float64, requires_grad=True)
    bf_expanded = bf.repeat(n_p, 1)
    conv_flat = torch.clamp(conv_out.reshape(n_p*nf, n) + bf_expanded, min=0)

    s1 = W1 @ conv_flat + b1
    X1 = torch.clamp(s1, min=0)

    s  = W2 @ X1 + b2
    exp_s = torch.exp(s - torch.max(s, dim=0).values)
    P = exp_s / torch.sum(exp_s, dim=0)

    loss = -torch.mean(torch.sum(Y_t * torch.log(P + 1e-12), dim=0))

    loss.backward()

    return {
        'Fs': Fs.grad.numpy(),
        'W1': W1.grad.numpy(),
        'b1': b1.grad.numpy(),
        'W2': W2.grad.numpy(),
        'b2': b2.grad.numpy(),
        'bf': bf.grad.numpy()
    }

# compare on small subset
n_small  = 5
nf_small = 2
nh_small = 4
f        = 4
n_out    = 32 // f
n_p      = n_out * n_out

params_small = {
    'Fs': params['Fs'][:, :nf_small],
     'bf': np.zeros((nf_small, 1), dtype=np.float32),
    'W1': params['W1'][:nh_small, :n_p*nf_small],
    'b1': params['b1'][:nh_small],
    'W2': params['W2'][:, :nh_small],
    'b2': params['b2'],
}

MX_small = MX[:, :, :n_small]
Y_small  = Y[:, :n_small]

conv_flat_s, X1_s, P_s = forward_pass(MX_small, params_small, n_p, nf_small, n_small)
grads_np = backward_pass(MX_small, params_small, conv_flat_s, X1_s, P_s, Y_small, n_p, nf_small, n_small, lam=0)
grads_torch = compute_grads_torch(MX_small, params_small, Y_small, n_p, nf_small, n_small)

print("Fs grad match:",  np.allclose(grads_np['Fs'], grads_torch['Fs'], atol=1e-4))
print("W1 grad match:",  np.allclose(grads_np['W1'], grads_torch['W1'], atol=1e-4))
print("b1 grad match:",  np.allclose(grads_np['b1'], grads_torch['b1'], atol=1e-4))
print("W2 grad match:",  np.allclose(grads_np['W2'], grads_torch['W2'], atol=1e-4))
print("b2 grad match:",  np.allclose(grads_np['b2'], grads_torch['b2'], atol=1e-4))
print("bf grad match:",  np.allclose(grads_np['bf'], grads_torch['bf'], atol=1e-4))