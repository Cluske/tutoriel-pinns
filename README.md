# PINN – transferts de chaleur, de matière et dynamique des fluides

Mise en pratique des Physics-Informed Neural Networks (PINN) en PyTorch, sur des cas simples dont on connaît la solution de référence.

## TP 1 – Équation de la chaleur 1D instationnaire

Conduction dans une barre dont les extrémités sont maintenues à température nulle :

```
dT/dt = alpha * d2T/dx2       x dans [0, 1], t dans [0, 0.5], alpha = 1
T(0, t) = T(1, t) = 0
T(x, 0) = sin(pi x)
```

Solution exacte : `T(x, t) = sin(pi x) * exp(-alpha pi^2 t)`, utilisée pour valider le réseau.

**Méthode**
- réseau entièrement connecté (x, t) → T, 4 couches cachées de 32 neurones, activation tanh ;
- loss = résidu de l'EDP (dérivées par différentiation automatique) + conditions aux limites + condition initiale ;
- 5000 points de collocation tirés aléatoirement, 200 points sur les bords, 200 à t = 0 ;
- entraînement Adam (3000 itérations, lr = 1e-3) puis L-BFGS.

**Résultat** : erreur L2 relative d'environ **3e-3** par rapport à la solution exacte (grille 101 × 101).

![Profils de température](figures/tp1_profils.png)

![Champs PINN, analytique et écart](figures/tp1_champs.png)

![Convergence](figures/tp1_convergence.png)

## Lancer les calculs

```
pip install -r requirements.txt
python tp1_chaleur.py
```

Le calcul prend quelques minutes sur un CPU. Les figures sont enregistrées dans `figures/`.

## Référence

Raissi, M., Perdikaris, P., Karniadakis, G.E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
