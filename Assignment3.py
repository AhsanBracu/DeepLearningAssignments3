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


import copy
import matplotlib.pyplot as plt

cifar_dir = "Datasets/cifar-10-batches-py/"

def load_all_batches():
    X_all, Y_all, y_all = load_cifar_batch(cifar_dir + 'data_batch_1')
    for i in range(2, 6):
        Xi, Yi, yi = load_cifar_batch(cifar_dir + f'data_batch_{i}')
        X_all = np.hstack([X_all, Xi])
        Y_all = np.hstack([Y_all, Yi])
        y_all = np.concatenate([y_all, yi])
    return X_all, Y_all, y_all

def compute_loss(P, y):
    n = P.shape[1]
    return -np.sum(np.log(P[y, np.arange(n)] + 1e-12)) / n

def compute_accuracy(P, y):
    return np.mean(np.argmax(P, axis=0) == y)

def cyclic_lr(t, eta_min, eta_max, n_s):
    l = t // (2 * n_s)
    if 2*l*n_s <= t <= (2*l+1)*n_s:
        return eta_min + ((t - 2*l*n_s) / n_s) * (eta_max - eta_min)
    else:
        return eta_max - ((t - (2*l+1)*n_s) / n_s) * (eta_max - eta_min)

def mini_batch_gd(MX_train, Y_train, y_train, MX_val, Y_val, y_val,
                  params, n_p, nf, eta_min, eta_max, n_s, n_cycles, lam, n_batch):
    trained = copy.deepcopy(params)
    n = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    total_steps = 2 * n_cycles * n_s
    batch_pos   = 0
    idx         = rng.permutation(n)
    MX_shuf     = MX_train[:, :, idx]
    Y_shuf      = Y_train[:, idx]
    y_shuf      = y_train[idx]

    for t in range(total_steps):
        if batch_pos + n_batch > n:
            idx       = rng.permutation(n)
            MX_shuf   = MX_train[:, :, idx]
            Y_shuf    = Y_train[:, idx]
            y_shuf    = y_train[idx]
            batch_pos = 0

        MX_batch  = MX_shuf[:, :, batch_pos:batch_pos+n_batch]
        Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
        batch_pos += n_batch

        eta_t = cyclic_lr(t, eta_min, eta_max, n_s)

        conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)
        grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

        for key in trained:
            trained[key] -= eta_t * grads[key]

        if t % 100 == 0:
            conv_flat_t, X1_t, P_t = forward_pass(MX_train, trained, n_p, nf, n)
            conv_flat_v, X1_v, P_v = forward_pass(MX_val,   trained, n_p, nf, Y_val.shape[1])

            t_loss = compute_loss(P_t, y_train)
            v_loss = compute_loss(P_v, y_val)
            t_acc  = compute_accuracy(P_t, y_train)
            v_acc  = compute_accuracy(P_v, y_val)

            train_losses.append(t_loss); val_losses.append(v_loss)
            train_accs.append(t_acc);    val_accs.append(v_acc)
            update_steps.append(t)

            print(f't={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps


# doubles each cycle
def mini_batch_gd_increasing(MX_train, Y_train, y_train, MX_val, Y_val, y_val,
                              params, n_p, nf, eta_min, eta_max, step_1, n_cycles, lam, n_batch):
    trained = copy.deepcopy(params)
    n   = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    idx     = rng.permutation(n)
    MX_shuf = MX_train[:, :, idx]
    Y_shuf  = Y_train[:, idx]
    y_shuf  = y_train[idx]
    batch_pos = 0

    t = 0
    for cycle in range(n_cycles):
        n_s          = step_1 * (2 ** cycle)   
        cycle_steps  = 2 * n_s

        for step in range(cycle_steps):
            if batch_pos + n_batch > n:
                idx       = rng.permutation(n)
                MX_shuf   = MX_train[:, :, idx]
                Y_shuf    = Y_train[:, idx]
                y_shuf    = y_train[idx]
                batch_pos = 0

            MX_batch  = MX_shuf[:, :, batch_pos:batch_pos+n_batch]
            Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
            batch_pos += n_batch

            eta_t = cyclic_lr(step, eta_min, eta_max, n_s)

            conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)
            grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

            for key in trained:
                trained[key] -= eta_t * grads[key]

            if t % 100 == 0:
                conv_flat_t, X1_t, P_t = forward_pass(MX_train, trained, n_p, nf, n)
                conv_flat_v, X1_v, P_v = forward_pass(MX_val,   trained, n_p, nf, Y_val.shape[1])

                t_loss = compute_loss(P_t, y_train)
                v_loss = compute_loss(P_v, y_val)
                t_acc  = compute_accuracy(P_t, y_train)
                v_acc  = compute_accuracy(P_v, y_val)

                train_losses.append(t_loss); val_losses.append(v_loss)
                train_accs.append(t_acc);    val_accs.append(v_acc)
                update_steps.append(t)

                print(f'cycle={cycle} t={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

            t += 1

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps


def plot_curves(train_losses, val_losses, train_accs, val_accs, update_steps, title=''):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title)

    axs[0].plot(update_steps, train_losses, label='training loss')
    axs[0].plot(update_steps, val_losses,   label='test loss', color='red')
    axs[0].set_xlabel('update step')
    axs[0].set_ylabel('Loss')
    axs[0].legend()

    axs[1].plot(update_steps, train_accs, label='training accuracy')
    axs[1].plot(update_steps, val_accs,   label='test accuracy', color='red')
    axs[1].set_xlabel('update step')
    axs[1].set_ylabel('Accuracy')
    axs[1].legend()

    plt.tight_layout()
    plt.savefig(f'curves_{title}.png', dpi=150, bbox_inches='tight')
    plt.show()

# load data
X_all, Y_all, y_all = load_all_batches()
X_test, Y_test, y_test = load_cifar_batch(cifar_dir + 'test_batch')

X_all, _, X_test = normalize(X_all, X_all, X_test)

X_train = X_all[:, :49000]
Y_train = Y_all[:, :49000]
y_train = y_all[:49000]
X_val   = X_all[:, 49000:]
Y_val   = Y_all[:, 49000:]
y_val   = y_all[49000:]

# pre-compute MX
# f     = 4
# n_out = 32 // f
# n_p   = n_out * n_out
# nf    = 10
# nh    = 50

# print("Computing MX for training data...")
# MX_train = images_to_MX(X_train, f)
# print("Computing MX for val data...")
# MX_val   = images_to_MX(X_val,   f)
# print("Computing MX for test data...")
# MX_test  = images_to_MX(X_test,  f)

# initialize and train
# params = initialize_network(f, nf, nh, n_p)

# trained, train_losses, val_losses, train_accs, val_accs, update_steps = mini_batch_gd(
#     MX_train, Y_train, y_train,
#     MX_val,   Y_val,   y_val,
#     params, n_p, nf,
#     eta_min=1e-5, eta_max=1e-1,
#     n_s=800, n_cycles=3, lam=0.003, n_batch=100)

# plot_curves(train_losses, val_losses, train_accs, val_accs, update_steps,
#             title='f4_nf10_nh50_3cycles')

# # test accuracy
# _, _, P_test = forward_pass(MX_test, trained, n_p, nf, X_test.shape[1])
# print(f'Test accuracy: {compute_accuracy(P_test, y_test):.4f}')


import time

architectures = [
    {'f': 2,  'nf': 3,   'nh': 50},
    {'f': 4,  'nf': 10,  'nh': 50},
    {'f': 8,  'nf': 40,  'nh': 50},
    {'f': 16, 'nf': 160, 'nh': 50},
]

results = [
    {'f': 2,  'nf': 3,   'test_acc': 0.5162, 'time': 208.3},
    {'f': 4,  'nf': 10,  'test_acc': 0.5602, 'time': 165.4},
    {'f': 8,  'nf': 40,  'test_acc': 0.5850, 'time': 146.6},
    {'f': 16, 'nf': 160, 'test_acc': 0.5648, 'time': 241.1},
]

# for arch in architectures:
#     f   = arch['f']
#     nf  = arch['nf']
#     nh  = arch['nh']
#     n_out = 32 // f
#     n_p   = n_out * n_out

#     print(f"\nf={f}, nf={nf}, nh={nh}")

#     print("Computing MX...")
#     t0       = time.time()
#     MX_tr    = images_to_MX(X_train, f)
#     MX_va    = images_to_MX(X_val,   f)
#     MX_te    = images_to_MX(X_test,  f)

#     params   = initialize_network(f, nf, nh, n_p)

#     trained, train_losses, val_losses, train_accs, val_accs, update_steps = mini_batch_gd(
#         MX_tr, Y_train, y_train,
#         MX_va, Y_val,   y_val,
#         params, n_p, nf,
#         eta_min=1e-5, eta_max=1e-1,
#         n_s=800, n_cycles=3, lam=0.003, n_batch=100)

#     t1 = time.time()
#     elapsed = t1 - t0

#     _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
#     test_acc   = compute_accuracy(P_te, y_test)

#     print(f"Test accuracy: {test_acc:.4f}  Time: {elapsed:.1f}s")
#     results.append({'f': f, 'nf': nf, 'test_acc': test_acc, 'time': elapsed})

#     plot_curves(train_losses, val_losses, train_accs, val_accs, update_steps,
#                 title=f'f{f}_nf{nf}_nh{nh}_3cycles')

# for arch in [{'f': 4, 'nf': 10, 'nh': 50}, {'f': 8, 'nf': 40, 'nh': 50}]:
#     f     = arch['f']
#     nf    = arch['nf']
#     nh    = arch['nh']
#     n_out = 32 // f
#     n_p   = n_out * n_out

#     print(f"\nf={f}, nf={nf}, nh={nh} — train for longer")

#     MX_tr = images_to_MX(X_train, f)
#     MX_va = images_to_MX(X_val,   f)
#     MX_te = images_to_MX(X_test,  f)

#     params = initialize_network(f, nf, nh, n_p)

#     trained, train_losses, val_losses, train_accs, val_accs, update_steps = mini_batch_gd_increasing(
#         MX_tr, Y_train, y_train,
#         MX_va, Y_val,   y_val,
#         params, n_p, nf,
#         eta_min=1e-5, eta_max=1e-1,
#         step_1=800, n_cycles=3, lam=0.003, n_batch=100)

#     _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
#     test_acc   = compute_accuracy(P_te, y_test)
#     print(f"Test accuracy: {test_acc:.4f}")

#     plot_curves(train_losses, val_losses, train_accs, val_accs, update_steps,
#                 title=f'f{f}_nf{nf}_nh{nh}_longer')



# # bar charts
# labels    = [f"f={r['f']},nf={r['nf']}" for r in results]
# test_accs = [r['test_acc'] for r in results]
# times     = [r['time']     for r in results]

# fig, axs = plt.subplots(1, 2, figsize=(12, 4))

# axs[0].bar(labels, test_accs, color='steelblue')
# axs[0].set_ylabel('Test Accuracy')
# axs[0].set_title('Test Accuracy per Architecture')
# axs[0].set_ylim(0, 1)

# axs[1].bar(labels, times, color='coral')
# axs[1].set_ylabel('Training Time (s)')
# axs[1].set_title('Training Time per Architecture')

# plt.tight_layout()
# plt.savefig('bar_charts_architectures.png', dpi=150, bbox_inches='tight')
# plt.show()

# for r in results:
#     print(f"f={r['f']:2d} nf={r['nf']:3d} | test_acc={r['test_acc']:.4f} | time={r['time']:.1f}s")



# f, nf, nh = 4, 40, 50
# n_out = 32 // f
# n_p   = n_out * n_out

# print(f"\nf={f}, nf={nf}, nh={nh} — width experiment")

# MX_tr = images_to_MX(X_train, f)
# MX_va = images_to_MX(X_val,   f)
# MX_te = images_to_MX(X_test,  f)

# params = initialize_network(f, nf, nh, n_p)

# trained, train_losses, val_losses, train_accs, val_accs, update_steps = mini_batch_gd_increasing(
#     MX_tr, Y_train, y_train,
#     MX_va, Y_val,   y_val,
#     params, n_p, nf,
#     eta_min=1e-5, eta_max=1e-1,
#     step_1=800, n_cycles=3, lam=0.003, n_batch=100)

# _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
# print(f"Test accuracy: {compute_accuracy(P_te, y_test):.4f}")

# plot_curves(train_losses, val_losses, train_accs, val_accs, update_steps,
#             title='f4_nf40_nh50_longer')


# exercise 4: label smoothing
def label_smooth(Y, eps=0.1, K=10):
    return Y * (1 - eps) + eps / K

def backward_pass_smooth(MX, params, conv_flat, X1, P, Y, n_p, nf, n, lam, eps=0.1):
    W1 = params['W1']
    W2 = params['W2']
    Fs = params['Fs']

    Y_smooth = label_smooth(Y, eps=eps)
    G = -(Y_smooth - P)

    grad_W2 = (1/n) * G @ X1.T + 2*lam*W2
    grad_b2 = (1/n) * np.sum(G, axis=1, keepdims=True)

    G = W2.T @ G
    G = G * (X1 > 0)

    grad_W1 = (1/n) * G @ conv_flat.T + 2*lam*W1
    grad_b1 = (1/n) * np.sum(G, axis=1, keepdims=True)

    G_batch = W1.T @ G
    G_batch = G_batch * (conv_flat > 0)

    GG      = G_batch.reshape((n_p, nf, n), order='C')
    MXt     = np.transpose(MX, (1, 0, 2))

    grad_Fs = (1/n) * np.einsum('ijn, jln -> il', MXt, GG, optimize=True) + 2*lam*Fs
    G_batch_3d = G_batch.reshape((n_p, nf, n), order='C')
    grad_bf = (1/n) * np.sum(G_batch_3d, axis=(0, 2), keepdims=False).reshape(nf, 1)

    return {'Fs': grad_Fs,
            'W1': grad_W1, 'b1': grad_b1,
            'W2': grad_W2, 'b2': grad_b2, 'bf': grad_bf}


def mini_batch_gd_increasing_smooth(MX_train, Y_train, y_train, MX_val, Y_val, y_val,
                                     params, n_p, nf, eta_min, eta_max, step_1, n_cycles,
                                     lam, n_batch, smooth=False, eps=0.1):
    trained = copy.deepcopy(params)
    n   = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    idx     = rng.permutation(n)
    MX_shuf = MX_train[:, :, idx]
    Y_shuf  = Y_train[:, idx]
    y_shuf  = y_train[idx]
    batch_pos = 0

    t = 0
    for cycle in range(n_cycles):
        n_s         = step_1 * (2 ** cycle)
        cycle_steps = 2 * n_s

        for step in range(cycle_steps):
            if batch_pos + n_batch > n:
                idx       = rng.permutation(n)
                MX_shuf   = MX_train[:, :, idx]
                Y_shuf    = Y_train[:, idx]
                y_shuf    = y_train[idx]
                batch_pos = 0

            MX_batch  = MX_shuf[:, :, batch_pos:batch_pos+n_batch]
            Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
            batch_pos += n_batch

            eta_t = cyclic_lr(step, eta_min, eta_max, n_s)

            conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)

            if smooth:
                grads = backward_pass_smooth(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam, eps)
            else:
                grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

            for key in trained:
                trained[key] -= eta_t * grads[key]

            if t % 100 == 0:
                conv_flat_t, X1_t, P_t = forward_pass(MX_train, trained, n_p, nf, n)
                conv_flat_v, X1_v, P_v = forward_pass(MX_val,   trained, n_p, nf, Y_val.shape[1])

                t_loss = compute_loss(P_t, y_train)
                v_loss = compute_loss(P_v, y_val)
                t_acc  = compute_accuracy(P_t, y_train)
                v_acc  = compute_accuracy(P_v, y_val)

                train_losses.append(t_loss); val_losses.append(v_loss)
                train_accs.append(t_acc);    val_accs.append(v_acc)
                update_steps.append(t)

                print(f'cycle={cycle} t={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

            t += 1

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps


# f, nf, nh = 4, 40, 300
# n_out = 32 // f
# n_p   = n_out * n_out

f, nf, nh = 4, 80, 500
n_out = 32 // f
n_p   = n_out * n_out

MX_tr = images_to_MX(X_train, f)
MX_va = images_to_MX(X_val,   f)
MX_te = images_to_MX(X_test,  f)

# without label smoothing
# print("Without label smoothing")
# params = initialize_network(f, nf, nh, n_p)
# trained_no_smooth, tl, vl, ta, va, us = mini_batch_gd_increasing_smooth(
#     MX_tr, Y_train, y_train, MX_va, Y_val, y_val,
#     params, n_p, nf,
#     eta_min=1e-5, eta_max=1e-1,
#     step_1=800, n_cycles=4, lam=0.0025, n_batch=100, smooth=False)

# _, _, P_te = forward_pass(MX_te, trained_no_smooth, n_p, nf, X_test.shape[1])
# print(f"Test accuracy (no smooth): {compute_accuracy(P_te, y_test):.4f}")
# plot_curves(tl, vl, ta, va, us, title='f4_nf40_nh300_no_smooth')

# with label smoothing
# print(f"\nBonus Step 1: f={f}, nf={nf}, nh={nh} — wider network")
# params = initialize_network(f, nf, nh, n_p)

# trained, tl, vl, ta, va, us = mini_batch_gd_increasing_smooth(
#     MX_tr, Y_train, y_train, MX_va, Y_val, y_val,
#     params, n_p, nf,
#     eta_min=1e-5, eta_max=1e-1,
#     step_1=800, n_cycles=4, lam=0.0025, n_batch=100, smooth=True, eps=0.1)

# _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
# print(f"Test accuracy: {compute_accuracy(P_te, y_test):.4f}")
# plot_curves(tl, vl, ta, va, us, title='bonus_f4_nf80_nh500_smooth')

# data augmentation: horizontal flip 
def augment_MX(X_train, y_indices, f):
    n_out = 32 // f
    n_p   = n_out * n_out
    n     = len(y_indices)
    X_ims = np.transpose(X_train[:, y_indices].reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    MX    = np.zeros((n_p, f*f*3, n), dtype=np.float32)
    for i in range(n):
        im = X_ims[:, :, :, i]
        if np.random.rand() < 0.5:
            im = im[:, ::-1, :]  
        l = 0
        for row in range(n_out):
            for col in range(n_out):
                patch = im[row*f:(row+1)*f, col*f:(col+1)*f, :]
                MX[l, :, i] = patch.reshape((f*f*3,), order='C')
                l += 1
    return MX

def augment_batch_MX(X_flat, indices, f):
    n     = len(indices)
    n_out = 32 // f
    n_p   = n_out * n_out
    X_ims = np.transpose(X_flat[:, indices].reshape((32, 32, 3, n), order='F'), (1, 0, 2, 3))
    MX    = np.zeros((n_p, f*f*3, n), dtype=np.float32)
    for i in range(n):
        im = X_ims[:, :, :, i]
        if np.random.rand() < 0.5:
            im = im[:, ::-1, :]
        l = 0
        for row in range(n_out):
            for col in range(n_out):
                patch = im[row*f:(row+1)*f, col*f:(col+1)*f, :]
                MX[l, :, i] = patch.reshape((f*f*3,), order='C')
                l += 1
    return MX

def mini_batch_gd_augment(X_train_raw, Y_train, y_train, MX_val, Y_val, y_val,
                           params, n_p, nf, f, eta_min, eta_max, step_1, n_cycles,
                           lam, n_batch, smooth=False, eps=0.1):
    trained = copy.deepcopy(params)
    n   = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    batch_pos = 0
    idx       = rng.permutation(n)
    Y_shuf    = Y_train[:, idx]
    y_shuf    = y_train[idx]

    t = 0
    for cycle in range(n_cycles):
        n_s         = step_1 * (2 ** cycle)
        cycle_steps = 2 * n_s

        for step in range(cycle_steps):
            if batch_pos + n_batch > n:
                idx       = rng.permutation(n)
                Y_shuf    = Y_train[:, idx]
                y_shuf    = y_train[idx]
                batch_pos = 0

            batch_idx = idx[batch_pos:batch_pos+n_batch]
            Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
            batch_pos += n_batch

            # augment on the fly for this batch
            MX_batch = augment_batch_MX(X_train_raw, batch_idx, f)

            eta_t = cyclic_lr(step, eta_min, eta_max, n_s)

            conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)

            if smooth:
                grads = backward_pass_smooth(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam, eps)
            else:
                grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

            for key in trained:
                trained[key] -= eta_t * grads[key]

            if t % 100 == 0:
                conv_flat_t, X1_t, P_t = forward_pass(MX_tr, trained, n_p, nf, n)
                conv_flat_v, X1_v, P_v = forward_pass(MX_va, trained, n_p, nf, Y_val.shape[1])

                t_loss = compute_loss(P_t, y_train)
                v_loss = compute_loss(P_v, y_val)
                t_acc  = compute_accuracy(P_t, y_train)
                v_acc  = compute_accuracy(P_v, y_val)

                train_losses.append(t_loss); val_losses.append(v_loss)
                train_accs.append(t_acc);    val_accs.append(v_acc)
                update_steps.append(t)

                print(f'cycle={cycle} t={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

            t += 1

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps

# print(f"\nBonus Step 2: f={f}, nf={nf}, nh={nh} — wider + augmentation")
# params = initialize_network(f, nf, nh, n_p)

# trained, tl, vl, ta, va, us = mini_batch_gd_augment(
#     X_train, Y_train, y_train,
#     MX_va, Y_val, y_val,
#     params, n_p, nf, f,
#     eta_min=1e-5, eta_max=1e-1,
#     step_1=800, n_cycles=4, lam=0.0025, n_batch=100, smooth=True, eps=0.1)

# _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
# print(f"Test accuracy: {compute_accuracy(P_te, y_test):.4f}")
# plot_curves(tl, vl, ta, va, us, title='bonus_f4_nf80_nh500_augment')


def mini_batch_gd_augment_fast(MX_train_orig, MX_train_flip, Y_train, y_train, MX_val, Y_val, y_val,
                                params, n_p, nf, eta_min, eta_max, step_1, n_cycles,
                                lam, n_batch, smooth=False, eps=0.1):
    trained = copy.deepcopy(params)
    n   = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    batch_pos = 0
    idx       = rng.permutation(n)
    Y_shuf    = Y_train[:, idx]
    y_shuf    = y_train[idx]

    t = 0
    for cycle in range(n_cycles):
        n_s         = step_1 * (2 ** cycle)
        cycle_steps = 2 * n_s

        for step in range(cycle_steps):
            if batch_pos + n_batch > n:
                idx       = rng.permutation(n)
                Y_shuf    = Y_train[:, idx]
                y_shuf    = y_train[idx]
                batch_pos = 0

            batch_idx = idx[batch_pos:batch_pos+n_batch]
            Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
            batch_pos += n_batch

            flip_mask = np.random.rand(n_batch) < 0.5
            MX_batch  = np.where(
                flip_mask[np.newaxis, np.newaxis, :],
                MX_train_flip[:, :, batch_idx],
                MX_train_orig[:, :, batch_idx]
            )

            eta_t = cyclic_lr(step, eta_min, eta_max, n_s)

            conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)

            if smooth:
                grads = backward_pass_smooth(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam, eps)
            else:
                grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

            for key in trained:
                trained[key] -= eta_t * grads[key]

            if t % 100 == 0:
                conv_flat_t, X1_t, P_t = forward_pass(MX_tr_orig, trained, n_p, nf, n)
                conv_flat_v, X1_v, P_v = forward_pass(MX_va,      trained, n_p, nf, Y_val.shape[1])

                t_loss = compute_loss(P_t, y_train)
                v_loss = compute_loss(P_v, y_val)
                t_acc  = compute_accuracy(P_t, y_train)
                v_acc  = compute_accuracy(P_v, y_val)

                train_losses.append(t_loss); val_losses.append(v_loss)
                train_accs.append(t_acc);    val_accs.append(v_acc)
                update_steps.append(t)

                print(f'cycle={cycle} t={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

            t += 1

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps


# pre-compute original and flipped MX
# f, nf, nh = 4, 80, 500
# n_out = 32 // f
# n_p   = n_out * n_out

# print("Computing MX original...")
# MX_tr_orig = images_to_MX(X_train, f)

# print("Computing MX flipped...")
# X_train_flip = X_train.reshape(32, 32, 3, X_train.shape[1], order='F')
# X_train_flip = X_train_flip[:, ::-1, :, :].reshape(3072, X_train.shape[1], order='F')
# MX_tr_flip   = images_to_MX(X_train_flip, f)

# print("Computing MX val and test...")
# MX_va = images_to_MX(X_val,   f)
# MX_te = images_to_MX(X_test,  f)

# print(f"\nBonus Step 2: f={f}, nf={nf}, nh={nh} — wider + augmentation")
# params = initialize_network(f, nf, nh, n_p)

# trained, tl, vl, ta, va, us = mini_batch_gd_augment_fast(
#     MX_tr_orig, MX_tr_flip, Y_train, y_train,
#     MX_va, Y_val, y_val,
#     params, n_p, nf,
#     eta_min=1e-5, eta_max=1e-1,
#     step_1=800, n_cycles=4, lam=0.0025, n_batch=100, smooth=True, eps=0.1)

# _, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
# print(f"Test accuracy: {compute_accuracy(P_te, y_test):.4f}")
# plot_curves(tl, vl, ta, va, us, title='bonus_f4_nf80_nh500_augment')

def cyclic_lr_decay(step, eta_min, eta_max_base, n_s, cycle, decay=0.8):
    eta_max = eta_max_base * (decay ** cycle)
    if step <= n_s:
        return eta_min + (step / n_s) * (eta_max - eta_min)
    else:
        return eta_max - ((step - n_s) / n_s) * (eta_max - eta_min)

def mini_batch_gd_decay(MX_train, Y_train, y_train, MX_val, Y_val, y_val,
                         params, n_p, nf, eta_min, eta_max, step_1, n_cycles,
                         lam, n_batch, smooth=False, eps=0.1, decay=0.8):
    trained = copy.deepcopy(params)
    n   = Y_train.shape[1]
    rng = np.random.default_rng(42)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []

    idx     = rng.permutation(n)
    MX_shuf = MX_train[:, :, idx]
    Y_shuf  = Y_train[:, idx]
    y_shuf  = y_train[idx]
    batch_pos = 0

    t = 0
    for cycle in range(n_cycles):
        n_s         = step_1 * (2 ** cycle)
        cycle_steps = 2 * n_s

        for step in range(cycle_steps):
            if batch_pos + n_batch > n:
                idx       = rng.permutation(n)
                MX_shuf   = MX_train[:, :, idx]
                Y_shuf    = Y_train[:, idx]
                y_shuf    = y_train[idx]
                batch_pos = 0

            MX_batch  = MX_shuf[:, :, batch_pos:batch_pos+n_batch]
            Y_batch   = Y_shuf[:, batch_pos:batch_pos+n_batch]
            batch_pos += n_batch

            eta_t = cyclic_lr_decay(step, eta_min, eta_max, n_s, cycle, decay)

            conv_flat, X1, P = forward_pass(MX_batch, trained, n_p, nf, n_batch)

            if smooth:
                grads = backward_pass_smooth(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam, eps)
            else:
                grads = backward_pass(MX_batch, trained, conv_flat, X1, P, Y_batch, n_p, nf, n_batch, lam)

            for key in trained:
                trained[key] -= eta_t * grads[key]

            if t % 100 == 0:
                conv_flat_t, X1_t, P_t = forward_pass(MX_train, trained, n_p, nf, n)
                conv_flat_v, X1_v, P_v = forward_pass(MX_val,   trained, n_p, nf, Y_val.shape[1])

                t_loss = compute_loss(P_t, y_train)
                v_loss = compute_loss(P_v, y_val)
                t_acc  = compute_accuracy(P_t, y_train)
                v_acc  = compute_accuracy(P_v, y_val)

                train_losses.append(t_loss); val_losses.append(v_loss)
                train_accs.append(t_acc);    val_accs.append(v_acc)
                update_steps.append(t)

                print(f'cycle={cycle} t={t:5d} | eta={eta_t:.5f} | train loss={t_loss:.3f} acc={t_acc:.3f} | val loss={v_loss:.3f} acc={v_acc:.3f}')

            t += 1

    return trained, train_losses, val_losses, train_accs, val_accs, update_steps


f, nf, nh = 4, 80, 500
n_out = 32 // f
n_p   = n_out * n_out

MX_tr = images_to_MX(X_train, f)
MX_va = images_to_MX(X_val,   f)
MX_te = images_to_MX(X_test,  f)

print(f"\nBonus Step 3: f={f}, nf={nf}, nh={nh} — wider + label smooth + eta_max decay")
params = initialize_network(f, nf, nh, n_p)

trained, tl, vl, ta, va, us = mini_batch_gd_decay(
    MX_tr, Y_train, y_train,
    MX_va, Y_val,   y_val,
    params, n_p, nf,
    eta_min=1e-5, eta_max=1e-1,
    step_1=800, n_cycles=4, lam=0.0025, n_batch=100,
    smooth=True, eps=0.1, decay=0.8)

_, _, P_te = forward_pass(MX_te, trained, n_p, nf, X_test.shape[1])
print(f"Test accuracy: {compute_accuracy(P_te, y_test):.4f}")
plot_curves(tl, vl, ta, va, us, title='bonus_f4_nf80_nh500_decay')