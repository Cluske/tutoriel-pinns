# TP1 - Equation de la chaleur 1D instationnaire, resolue par PINN
#
#   dT/dt = alpha * d2T/dx2      x dans [0,1], t dans [0, 0.5]
#   T(0,t) = T(1,t) = 0          (extremites refroidies)
#   T(x,0) = sin(pi x)           (profil initial)
#
# Solution exacte : T = sin(pi x) * exp(-alpha pi^2 t)
# -> on s'en sert pour verifier ce que donne le reseau.

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from mlp import MLP

torch.manual_seed(0)  # pour retrouver les memes resultats a chaque lancement

alpha = 1.0
t_fin = 0.5


def T_exacte(x, t):
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)


# ---- points d'entrainement ----
# pas de maillage : on tire des points au hasard dans (x, t)
x_r = torch.rand(5000, 1)
t_r = torch.rand(5000, 1) * t_fin

# bords x=0 et x=1, T=0
x_b = torch.cat([torch.zeros(100, 1), torch.ones(100, 1)])
t_b = torch.rand(200, 1) * t_fin

# instant initial
x_0 = torch.rand(200, 1)
t_0 = torch.zeros(200, 1)
T_0 = torch.sin(np.pi * x_0)

# reseau : (x, t) -> T, 4 couches cachees de 32 neurones
model = MLP(n_in=2, n_out=1, n_hidden=32, n_layers=4)


def residu(x, t):
    # derivees calculees par autograd, pas de schema aux differences
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    T = model(x, t)
    un = torch.ones_like(T)
    T_t = torch.autograd.grad(T, t, un, create_graph=True)[0]
    T_x = torch.autograd.grad(T, x, un, create_graph=True)[0]
    T_xx = torch.autograd.grad(T_x, x, un, create_graph=True)[0]  # create_graph sinon pas de derivee seconde
    return T_t - alpha * T_xx


def calcul_loss():
    L_edp = (residu(x_r, t_r) ** 2).mean()
    L_cl = (model(x_b, t_b) ** 2).mean()
    L_ci = ((model(x_0, t_0) - T_0) ** 2).mean()
    return L_edp + L_cl + L_ci


# ---- entrainement ----
# Adam pour degrossir puis L-BFGS pour affiner
historique = []

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for i in range(3000):
    opt.zero_grad()
    loss = calcul_loss()
    loss.backward()
    opt.step()
    historique.append(loss.item())
    if i % 500 == 0:
        print(f"Adam   it {i:4d}   loss = {loss.item():.2e}")

n_adam = len(historique)

opt = torch.optim.LBFGS(model.parameters(), max_iter=500, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = calcul_loss()
    loss.backward()
    historique.append(loss.item())
    return loss


opt.step(closure)
print(f"L-BFGS fini         loss = {historique[-1]:.2e}")


# ---- comparaison avec la solution exacte ----
x = np.linspace(0, 1, 101)
t = np.linspace(0, t_fin, 101)
X, Tps = np.meshgrid(x, t)

with torch.no_grad():
    xx = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
    tt = torch.tensor(Tps.reshape(-1, 1), dtype=torch.float32)
    T_pinn = model(xx, tt).numpy().reshape(X.shape)

T_ex = T_exacte(X, Tps)
ecart = np.abs(T_pinn - T_ex)
err_L2 = np.linalg.norm(T_pinn - T_ex) / np.linalg.norm(T_ex)

print(f"erreur L2 relative : {err_L2:.2e}")
print(f"ecart max          : {ecart.max():.2e}")


# ---- figures ----
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# 1) profils T(x) a quelques instants
instants = [0.0, 0.05, 0.1, 0.2, 0.5]
couleurs = plt.cm.Blues(np.linspace(0.45, 0.95, len(instants)))

plt.figure(figsize=(6, 4))
for tv, c in zip(instants, couleurs):
    j = np.argmin(np.abs(t - tv))
    plt.plot(x, T_ex[j], color="k", lw=1)
    plt.plot(x[::4], T_pinn[j, ::4], "o", ms=4, mfc="none", mec=c, label=f"t = {tv}")
plt.plot([], [], color="k", lw=1, label="analytique")
plt.xlabel("x")
plt.ylabel("T")
plt.title("Profils de temperature : PINN (cercles) et solution exacte")
plt.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig("figures/tp1_profils.png", dpi=130)

# 2) champs T(x,t) : PINN, exact, ecart
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ext = [0, 1, 0, t_fin]
for a, champ, titre in zip(ax[:2], [T_pinn, T_ex], ["PINN", "Analytique"]):
    im = a.imshow(champ, origin="lower", extent=ext, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    a.set_title(titre)
    a.set_xlabel("x")
    fig.colorbar(im, ax=a, label="T")
ax[0].set_ylabel("t")
im = ax[2].imshow(ecart, origin="lower", extent=ext, aspect="auto", cmap="Greys")
ax[2].set_title(f"|PINN - exact|   (L2 rel. = {err_L2:.1e})")
ax[2].set_xlabel("x")
fig.colorbar(im, ax=ax[2], format="%.1e")
plt.tight_layout()
plt.savefig("figures/tp1_champs.png", dpi=130)

# 3) convergence
plt.figure(figsize=(6, 3.5))
plt.semilogy(historique, color="tab:blue", lw=1)
plt.axvline(n_adam, color="grey", ls="--", lw=0.8)
plt.text(n_adam * 0.97, max(historique) * 0.5, "Adam", ha="right", color="grey")
plt.text(n_adam * 1.03, max(historique) * 0.5, "L-BFGS", ha="left", color="grey")
plt.xlabel("iteration")
plt.ylabel("loss")
plt.title("Convergence de l'entrainement")
plt.tight_layout()
plt.savefig("figures/tp1_convergence.png", dpi=130)

plt.show()
