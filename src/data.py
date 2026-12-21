"""CIFAR-10 : split FIXE train / validation, pixels dans [0, 1] (aucune normalisation : elle est dans le modèle).

Validation    = les 5 000 PREMIÈRES images du train officiel (indices 0 à 4 999), environ 500 par classe.
Entraînement  = les 45 000 suivantes.
Test officiel = 10 000 images, réservées aux chiffres FINAUX (jamais de réglage dessus).

La validation contient les 1 024 images que test_project.py (outil du prof) utilise : sa précision locale
est donc mesurée sur des images que nos modèles n'ont jamais vues pendant l'entraînement.
"""
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

VAL_SIZE = 5000


def get_loaders(root="./data", batch_size=128, num_workers=2, download=False):
    augment = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
    plain = T.ToTensor()
    train_aug = CIFAR10(root, train=True, transform=augment, download=download)     # augment -> plain pour entraîner SANS augmentation (toutes les images du train)
    train_plain = CIFAR10(root, train=True, transform=plain, download=download)
    test = CIFAR10(root, train=False, transform=plain, download=download)
    kw = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available(), "persistent_workers": num_workers > 0}
    train_loader = DataLoader(Subset(train_aug, range(VAL_SIZE, len(train_aug))), batch_size=batch_size,
                              shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(Subset(train_plain, range(VAL_SIZE)), batch_size=256, shuffle=False, **kw)
    test_loader = DataLoader(test, batch_size=256, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


def first_n(loader, n, device):
    """Les n premiers exemples d'un loader NON mélangé : sous-ensemble d'évaluation fixe d'un run à l'autre."""
    xs, ys, k = [], [], 0
    for x, y in loader:
        xs.append(x); ys.append(y); k += len(y)
        if k >= n:
            break
    return torch.cat(xs)[:n].to(device), torch.cat(ys)[:n].to(device)
