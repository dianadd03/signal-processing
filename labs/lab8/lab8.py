import numpy as np
import matplotlib.pyplot as plt

## EXERCITIUL 1

# a)

fs = 1000
n = np.arange(fs)
t = n / fs

trend =  t ** 2 + 3 * t + 5
sezon = 3 *  np.sin(2 * np.pi * 10 *  t) +  np.sin(2 * np.pi * 25 * t)
zgomot = np.random.normal(0, 0.2, fs)

y = trend + sezon + zgomot

fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)

comp = [y, trend, sezon, zgomot]

for ax, c, titlu in zip(axs, comp, ["y", "trend", "sezon", "zgomot"]):
    ax.plot(t, c)
    ax.set_title(titlu)
    ax.set_ylabel("Val")
    ax.grid()

axs[-1].set_xlabel("Timp")
plt.tight_layout()
plt.savefig("ex1_a.pdf")
plt.show()

#b)
y_cen = y - np.mean(y)

autocor = np.correlate(y_cen, y_cen, "full")
autocor = autocor[autocor.size // 2 : ]
autocor = autocor / autocor[0]
print(autocor)

plt.figure(figsize=(12, 4))
plt.plot(n, autocor)
plt.title("Autocorelatia seriei")
plt.xlabel("Lag")
plt.ylabel("Autocor norm")
plt.grid()
plt.tight_layout()
plt.savefig("ex1_b.pdf")
plt.show()

#c)

p = 50
n_train = 800
X = np.ones((n_train - p, p + 1))

for i in range(p, n_train):
    X[i - p, 1:] = y[i - p:i][::-1]

tinta = y[p:n_train]

coef = np.linalg.lstsq(X, tinta, rcond=None)[0]

istoric = list(y[:n_train])
pred = []

for i in range(n_train, len(y)):
    trecut = np.array(istoric[-p:][::-1])
    acum = coef[0] + coef[1:] @ trecut
    pred.append(acum)
    istoric.append(acum)

mse = np.mean((y[n_train:] - pred) ** 2)
print("MSE:", mse)

plt.figure(figsize=(12, 4))
plt.plot(t[n_train:], y[n_train:], label="adevar")
plt.plot(t[n_train:], pred, label="predictii")
plt.xlabel("Timp")
plt.ylabel("Val")
plt.legend()
plt.grid()
plt.savefig("ex1_c.pdf")
plt.show()

#d)
n_train = 800
mse_min = np.inf

for p in [20, 35, 50, 100]:
    for m in [200, 400, 600]:

        start = n_train - m
        X = np.ones((m, p + 1))

        for i in range(start, n_train):
            X[i - start, 1:] = y[i - p:i][::-1]

        tinta = y[start:n_train]

        coef = np.linalg.lstsq(X, tinta, rcond=None)[0]

        istoric = list(y[:n_train])
        pred = []

        for i in range(n_train, len(y)):
            trecut = np.array(istoric[-p:][::-1])
            acum = coef[0] + coef[1:] @ trecut
            pred.append(acum)
            istoric.append(y[i])

        mse = np.mean((y[n_train:] - pred)**2)
        print(f"p={p}, m={m}, MSE={mse:.6f}")

        if mse < mse_min:
            mse_min = mse
            p_best = p
            m_best = m
            pred_best = pred.copy()

print("\np ales:", p_best)
print("m ales:", m_best)
print("MSE minim:", mse_min)

plt.figure(figsize=(12, 4))
plt.plot(t[n_train:], y[n_train:], label="adevar")
plt.plot(t[n_train:], pred_best, label="predictii")
plt.title(f"AR({p_best}), m={m_best}")
plt.xlabel("Timp [s]")
plt.ylabel("Val")
plt.legend()
plt.grid()
plt.savefig("ex1_d.pdf")
plt.show()