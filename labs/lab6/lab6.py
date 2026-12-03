import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import signal

## EXERCITIUL 1
# a)
B = 1
t = np.linspace(-3, 3, 2001)
x = np.sinc(B * t) ** 2

plt.figure()
plt.plot(t, x)
plt.title("sinc")
plt.xlabel("Timp")
plt.ylabel("Amplitudine")
plt.grid()
plt.savefig("ex1a.pdf")
plt.show()

#b) c)
plt.figure(figsize=(12, 8))

for i, fs in enumerate([1, 1.5, 2, 4]):
    Ts = 1 / fs
    n_max = int(3 * fs)
    n = np.arange(-n_max, n_max + 1)
    t_n = n * Ts
    x_n = np.sinc(B * t_n) ** 2

    x_rec = np.zeros_like(t)

    for k in range(len(n)):
        x_rec += x_n[k] * np.sinc((t - t_n[k]) / Ts)

    plt.subplot(2, 2, i + 1)
    plt.plot(t, x, label="Original")
    plt.scatter(t_n, x_n, color="red", label="Esantioane")
    plt.plot(t, x_rec, "--", label="Reconstruit")
    plt.title(f"fs = {fs} Hz")
    plt.xlabel("Timp ")
    plt.ylabel("Amplitudine")
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.savefig("ex1_bc.pdf")
plt.show()

#d)
#Pt B=7, functia se ingusteaza

## EXERCITIUL 2

def afiseaza_convolutii(x, titlu):
    fig, axes = plt.subplots(4, 1, figsize=(10, 9))
    fig.suptitle(titlu)

    for i in range(4):
        axes[i].plot(x)
        axes[i].set_title("Semnal initial" if i == 0 else f"Dupa convolutia {i}")
        axes[i].set_xlabel("Indicele n")
        axes[i].set_ylabel("Amplitudine")
        axes[i].grid()

        if i < 3:
            x = np.convolve(x, x, mode="full")

    plt.tight_layout()
    plt.show()


N = 100
x = np.random.rand(N)
fig, axes = plt.subplots(4, 1, figsize=(10, 9))
fig.suptitle("semnal random")

for i in range(4):
    axes[i].plot(x)
    axes[i].set_title("Semnal initial" if i == 0 else f"Dupa convolutia {i}")
    axes[i].set_xlabel("n")
    axes[i].set_ylabel("Amplitudine")
    axes[i].grid()
    if i < 3:
        x = np.convolve(x, x, mode="full")

plt.tight_layout()
plt.savefig("ex21.pdf")
plt.show()

x= np.zeros(N)
x[40:60] = 1
fig, axes = plt.subplots(4, 1, figsize=(10, 9))
fig.suptitle("Rectangular")

for i in range(4):
    axes[i].plot(x)
    axes[i].set_title("Semnal initial" if i == 0 else f"Dupa convolutia {i}")
    axes[i].set_xlabel("n")
    axes[i].set_ylabel("Amplitudine")
    axes[i].grid()
    if i < 3:
        x = np.convolve(x, x, mode="full")
plt.tight_layout()
plt.savefig("ex22.pdf")
plt.show()
# Prin convolutii repetate, forma semnalului devine mai neteda,iar lung si ampli cresc

## EXERCITIUL 3

N = 3
p = np.random.randint(-5, 6, size=N + 1)
q = np.random.randint(-5, 6, size=N + 1)

L = len(p) + len(q) - 1

prod_direct = np.zeros(L, dtype=int)

for i in range(len(p)):
    for j in range(len(q)):
        prod_direct[i + j] += p[i] * q[j]

P = np.fft.fft(p, n=L)
Q = np.fft.fft(q, n=L)

prod_fft = np.fft.ifft(P * Q)
prod_fft = np.rint(prod_fft.real).astype(int)

print("Coeficientii lui p:", p)
print("Coeficientii lui q:", q)
print("Produsul direct:   ", prod_direct)
print("Produsul prin FFT: ", prod_fft)
print("Rezultate egale:", np.array_equal(prod_direct, prod_fft))

## EXERCITIUL 4

n = 20
x = np.random.rand(n)
d = 5
y = np.roll(x, d)
X = np.fft.fft(x)
Y = np.fft.fft(y)

corelatie = np.fft.ifft(np.conj(X) * Y).real
d_corelatie = np.argmax(corelatie)

impuls = np.fft.ifft(Y / X).real
d_impartire = np.argmax(np.abs(impuls))

print("Deplasarea aleasa:", d)
print("Recuperata prin corelatie:", d_corelatie)
print("Recuperata prin impartire:", d_impartire)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].stem(np.arange(n), corelatie)
axes[0].set_title("Corelatia circulara")
axes[0].set_xlabel("Deplasare")
axes[0].grid()

axes[1].stem(np.arange(n), impuls)
axes[1].set_title("IFFT a raportului Y / X")
axes[1].set_xlabel("Deplasare")
axes[1].grid()
plt.tight_layout()
plt.savefig("ex4.pdf")
plt.show()
# Corelatia circ are max la poz 5, iar IFFT produce un impuls tot la poz 5

## EXERCITIUL 5

def rect(N):
    return np.pad(np.ones(N), (20, 20))


def hanning(N):
    n = np.arange(N)
    w = 0.5 * (1 - np.cos(2 * np.pi * n / N))
    return np.pad(w, (20, 20))


A = 1
f = 100
phi = 0
Nw = 200
fs = 1000
t = np.arange(-20, Nw + 20) / fs
x = A * np.sin(2 * np.pi * f * t + phi)

w_rect = rect(Nw)
w_hann = hanning(Nw)

x_rect = x * w_rect
x_hann = x * w_hann

fig, axes = plt.subplots(2, 2, figsize=(12, 7))

axes[0, 0].step(t, w_rect, where="post")
axes[0, 0].set_title("rect")
axes[0, 0].set_ylim(-0.1, 1.1)

axes[0, 1].plot(t, w_hann)
axes[0, 1].set_title("hanning")
axes[0, 1].set_ylim(-0.1, 1.1)

axes[1, 0].plot(t, x_rect)
axes[1, 0].set_title("sin_rect")

axes[1, 1].plot(t, x_hann)
axes[1, 1].set_title("sin_hanning")

for ax in axes.flat:
    ax.set_xlabel("timp")
    ax.set_ylabel("amplit")
    ax.grid()

plt.tight_layout()
plt.savefig("ex5.pdf")
plt.show()

## EXERCITIUL 6
#a)
date = pd.read_csv("lab5_files/Train.csv")

x = date["Count"].iloc[:72].to_numpy(dtype=float)
t = np.arange(len(x))

plt.figure(figsize=(12, 4))
plt.plot(t, x)
plt.title("Traficul pe 3 zile")
plt.xlabel("Timp")
plt.ylabel("Nr de vehicule")
plt.grid()
plt.savefig("ex6_a.pdf")
plt.show()

#b)
plt.figure(figsize=(12, 5))
plt.plot(t, x, color="gray", alpha=0.6, label="Date originale")

for w in [5, 9, 13, 17]:
    x_mediat = np.convolve(x, np.ones(w), mode="valid") / w
    t_mediat = np.arange(len(x_mediat)) + (w - 1) / 2
    plt.plot(t_mediat, x_mediat, label=f"w = {w}")

plt.title("Filtrare prin medie alunecatoare")
plt.xlabel("Timp [ore]")
plt.ylabel("Numar de vehicule")
plt.legend()
plt.grid()
plt.savefig("ex6_b.pdf")
plt.show()

#c)

Ts = 3600
fs = 1 / Ts
fc = 1 / (8 * 3600)
Wn = fc / (fs / 2)

print("Frecv esantionare:", fs, "Hz")
print("Frecv taiere:", fc, "Hz")
print("Frecv norm:", Wn)

#d)

b_butter, a_butter = signal.butter(5, Wn, btype="low")
b_cheby, a_cheby = signal.cheby1(5, 5, Wn, btype="low")

x_butter = signal.filtfilt(b_butter, a_butter, x)
x_cheby = signal.filtfilt(b_cheby, a_cheby, x)

w, H_b = signal.freqz(b_butter, a_butter)
_, H_c = signal.freqz(b_cheby, a_cheby)

plt.figure()
plt.plot(w / np.pi, 20 * np.log10(np.abs(H_b)), label="Butterworth")
plt.plot(w / np.pi, 20 * np.log10(np.abs(H_c)), label="Chebyshev")
plt.xlabel("Frecv norm")
plt.ylabel("Amplif [dB]")
plt.ylim(-60, 2)
plt.legend()
plt.grid()
plt.savefig("ex6_d.pdf")
plt.show()

#e)

plt.figure(figsize=(12, 5))
plt.plot(t, x, color="gray", alpha=0.6, label="Date originale")
plt.plot(t, x_butter, label="Butterworth, ordin 5")
plt.plot(t, x_cheby, label="Chebyshev, ordin 5, rp=5")
plt.title("Comp filtrelor")
plt.xlabel("Timp [ore]")
plt.ylabel("Nr de vehicule")
plt.legend()
plt.grid()
plt.savefig("ex6_e.pdf")
plt.show()

#f)
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

for ax in axes:
    ax.plot(t, x, color="gray", alpha=0.5, label="Date originale")

for ordin in [3, 5, 7]:
    b, a = signal.butter(ordin, Wn, btype="low")
    y = signal.filtfilt(b, a, x)
    axes[0].plot(t, y, label=f"Ordin {ordin}")

    b, a = signal.cheby1(ordin, 5, Wn, btype="low")
    y = signal.filtfilt(b, a, x)
    axes[1].plot(t, y, label=f"Ordin {ordin}")

axes[0].set_title("Butterworth - ordine dif")
axes[1].set_title("Chebyshev - ordine dif, rp=5")

for ax in axes:
    ax.set_xlabel("Timp [ore]")
    ax.set_ylabel("Nr de vehicule")
    ax.legend()
    ax.grid()

plt.tight_layout()
plt.savefig("ex6_f.pdf")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(t, x, color="gray", alpha=0.5, label="Date originale")

for rp in [0.5, 1, 5]:
    b, a = signal.cheby1(5, rp, Wn, btype="low")
    y = signal.filtfilt(b, a, x)
    plt.plot(t, y, label=f"rp = {rp} dB")

plt.title("Chebyshev - valori dif pt rp")
plt.xlabel("Timp [ore]")
plt.ylabel("Nr de vehicule")
plt.legend()
plt.grid()
plt.savefig("ex6_f1.pdf")
plt.show()