import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

## EXERCITIUL 1

fs = 1000
n = np.arange(fs)
t = n / fs

trend =  t ** 2 + 3 * t + 5
sezon = 3 *  np.sin(2 * np.pi * 10 *  t) +  np.sin(2 * np.pi * 25 * t)
zgomot = np.random.normal(0, 0.2, fs)

y = trend + sezon + zgomot

## EXERCITIUL 2

def mediere(y, alfa):
    s = np.zeros(len(y))
    s[0] = y[0]

    for i in range(1, len(y)):
        s[i] =  alfa * y[i] + (1-alfa) * s[i-1]
    return s

alfa = 0.3
s = mediere(y, alfa)

plt.figure(figsize=(12, 4))
plt.plot(t, y, label="Seria init")
plt.plot(t, s, label=f"Mediere cu alfa={alfa}")
plt.xlabel("Timp")
plt.legend()
plt.grid()
plt.savefig("ex2_mediere.pdf")
plt.show()

# cautare alfa optim

err_min = np.inf

for a in np.linspace(0, 1, 100):
    s = mediere(y, a)
    err = np.sum((s[:len(s)-1] - y[1:]) ** 2)

    if err < err_min:
        err_min = err
        best_alfa = a
        best_s = s.copy()

print("Alfa optim: ", best_alfa)
print("Eroare min: ", err_min)
plt.figure(figsize=(12, 4))
plt.plot(t, y, label="Seria init")
plt.plot(t, best_s, label=f"Mediere cu alfa={best_alfa}")
plt.xlabel("Timp")
plt.legend()
plt.grid()
plt.savefig("ex1.pdf")
plt.show()

def mediere_dubla(y, alfa, beta):
    s = np.zeros(len(y))
    b = np.zeros(len(y))

    s[0] = y[0]
    b[0] = y[1] - y[0]

    for i in range(1, len(y)):
        s[i] = alfa * y[i] + (1-alfa) * (s[i-1] +  b[i-1])
        b[i] = beta * (s[i] - s[i-1]) + (1 - beta) * b[i-1]

    return s, b

err_min = np.inf
alfas = np.linspace(0, 1, 11)
betas = np.linspace(0, 1, 11)

for etapa in range(3):
    pas_a = alfas[1] - alfas[0]
    pas_b = betas[1] - betas[0]

    for alfa in alfas:
        for beta in betas:
            s, b = mediere_dubla(y, alfa, beta)

            pred = s[1:-1] + b[1:-1]
            err = np.mean((pred - y[2:]) ** 2)

            if err < err_min:
                err_min = err
                best_alfa = alfa
                best_beta = beta

    print(f"Etapa {etapa+1}: alfa={best_alfa:.4f}, beta={best_beta:.4f}, MSE={err_min:.6f}")

    alfas = np.linspace(max(0, best_alfa-pas_a), min(1, best_alfa+pas_a), 11)
    betas = np.linspace(max(0, best_beta-pas_b), min(1, best_beta+pas_b), 11)

print("Alfa ales:", best_alfa)
print("Beta ales:", best_beta)
print("MSE minim:", err_min)

s, b = mediere_dubla(y, best_alfa, best_beta)
plt.figure(figsize=(12, 4))
plt.plot(t, y, label="Seria init")
plt.plot(t, s, label=f"Mediere dubla cu alfa={best_alfa}, beta={best_beta}")
plt.xlabel("Timp")
plt.legend()
plt.grid()
plt.savefig("ex2_dubla.pdf")
plt.show()

def mediere_tripla(y, alfa, beta, gamma, L):
    y_pad = np.pad(y, (L, 0), mode="edge")

    s = np.zeros(len(y_pad))
    b = np.zeros(len(y_pad))
    c = np.zeros(len(y_pad))
    pred = np.full(len(y_pad), np.nan)

    s[:L] = y[0]

    for i in range(L, len(y_pad)):
        pred[i] = s[i-1] + b[i-1] + c[i-L]

        s[i] = alfa * (y_pad[i] - c[i-L]) + (1 - alfa) * (s[i-1] + b[i-1])
        b[i] = beta * (s[i] - s[i-1]) + (1 - beta) * b[i-1]
        c[i] = gamma * (y_pad[i] - s[i] - b[i-1]) + (1 - gamma) * c[i-L]

    return s[L:], b[L:], c[L:], pred[L:]


err_min = np.inf
L = 200

alfas = np.linspace(0, 1, 11)
betas = np.linspace(0, 1, 11)
gammas = np.linspace(0, 1, 11)

for etapa in range(3):
    pas_a = alfas[1] - alfas[0]
    pas_b = betas[1] - betas[0]
    pas_g = gammas[1] - gammas[0]

    for alfa in alfas:
        for beta in betas:
            for gamma in gammas:
                s, b, c, pred = mediere_tripla(y, alfa, beta, gamma, L)
                err = np.mean((pred[2:] - y[2:]) ** 2)

                if err < err_min:
                    err_min = err
                    best_alfa = alfa
                    best_beta = beta
                    best_gamma = gamma

    print(f"Etapa {etapa+1}: alfa={best_alfa:.4f}, beta={best_beta:.4f}, gamma={best_gamma:.4f}, MSE={err_min:.6f}")

    alfas = np.linspace(max(0, best_alfa-pas_a), min(1, best_alfa+pas_a), 11)
    betas = np.linspace(max(0, best_beta-pas_b), min(1, best_beta+pas_b), 11)
    gammas = np.linspace(max(0, best_gamma-pas_g), min(1, best_gamma+pas_g), 11)

print("Alfa ales:", best_alfa)
print("Beta ales:", best_beta)
print("Gamma ales:", best_gamma)
print("MSE minim:", err_min)

s, b, c, pred = mediere_tripla(y, best_alfa, best_beta, best_gamma, L)

plt.figure(figsize=(12, 4))
plt.plot(t, y, label="Seria init")
plt.plot(t, pred, label=f"Mediere tripla cu alfa={best_alfa}, beta={best_beta}, gamma={best_gamma}")
plt.xlabel("Timp")
plt.legend()
plt.grid()
plt.savefig("ex2_tripla.pdf")
plt.show()

## EXERCITIUL 3

q = 20
n_train = 800
medii = np.zeros(len(y))
errs = np.zeros(len(y))

for i in range(q, len(y)):
    medii[i] = np.mean(y[i-q:i])
    errs[i] = y[i] - medii[i]

start = 2*q
X = np.zeros((n_train-start, q))

for i in range(start, n_train):
    X[i-start, :] = errs[i-q:i][::-1]

tinta = y[start:n_train] - medii[start:n_train]
coef = np.linalg.lstsq(X, tinta, rcond=None)[0]
pred = []

for i in range(n_train, len(y)):
    trecut = errs[i-q:i][::-1]
    acum = medii[i] + coef @ trecut
    pred.append(acum)

pred = np.array(pred)

mse = np.mean((y[n_train:] - pred) ** 2)
print("MSE MA:", mse)

plt.figure(figsize=(12, 4))
plt.plot(t[n_train:], y[n_train:], label="Val reale")
plt.plot(t[n_train:], pred, label=f"Pred MA({q})")
plt.xlabel("Timp")
plt.legend()
plt.grid()
plt.savefig("ex3.pdf")
plt.show()


## EXERCITIUL $

n_train = 800
err_min = np.inf
best_pred = None

for p in range(1, 11):
    for q in range(1, 11):
        try:
            model = ARIMA(y[:n_train], order=(p, 0, q)).fit()

            extins = model.append(y[n_train:], refit=False)
            pred = extins.predict(start=n_train, end=len(y)-1, dynamic=False)

        except np.linalg.LinAlgError:
            print(f"p={p}, q={q}: eroare numerica")
            continue

        err = np.mean((y[n_train:] - pred) ** 2)

        if err < err_min:
            err_min = err
            best_p = p
            best_q = q
            best_pred = pred.copy()

if best_pred is not None:
    print("p optim:", best_p)
    print("q optim:", best_q)
    print("MSE minim:", err_min)

    plt.figure(figsize=(12, 4))
    plt.plot(t[n_train:], y[n_train:], label="Val reale")
    plt.plot(t[n_train:], best_pred, label=f"Pred ARMA({best_p}, {best_q})")
    plt.xlabel("Timp")
    plt.legend()
    plt.grid()
    plt.savefig("ex4.pdf")
    plt.show()
else:
    print("Nu s-a obtinut niciun model valid.")