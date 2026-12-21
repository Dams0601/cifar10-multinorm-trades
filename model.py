"""DataLab A3 (groupe 6) : seul fichier lu par le correcteur.

    net = Net(); net.to(device); net.load_for_testing(project_dir=...); net.eval()
    log_probs = net(x)          # x : (N, 3, 32, 32), pixels dans [0, 1]  ->  (N, 10)

"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2471, 0.2435, 0.2616)


class PreActBlock(nn.Module):
    """Bloc résiduel « pré-activation » : BN -> ReLU -> conv, deux fois, plus un raccourci."""

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(c_in), nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2, self.conv2 = nn.BatchNorm2d(c_out), nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.shortcut = nn.Conv2d(c_in, c_out, 1, stride, bias=False) if stride != 1 or c_in != c_out else None

    def forward(self, x):
        out = F.relu(self.bn1(x))
        sc = self.shortcut(out) if self.shortcut is not None else x
        return self.conv2(F.relu(self.bn2(self.conv1(out)))) + sc


class PreActResNet18(nn.Module):
    """PreAct ResNet-18 (He et al. 2016), réseau de référence pour la robustesse sur CIFAR-10.
    La normalisation est faite DANS le modèle : l'entrée reste en [0, 1], l'échelle où ε est mesuré."""

    def __init__(self, width=64):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        w = width
        self.conv1 = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        blocks = [(w, w, 1), (w, w, 1), (w, 2 * w, 2), (2 * w, 2 * w, 1),
                  (2 * w, 4 * w, 2), (4 * w, 4 * w, 1), (4 * w, 8 * w, 2), (8 * w, 8 * w, 1)]
        self.layers = nn.Sequential(*[PreActBlock(*b) for b in blocks])
        self.bn = nn.BatchNorm2d(8 * w)
        self.linear = nn.Linear(8 * w, 10)

    def forward(self, x):
        out = self.layers(self.conv1((x - self.mean) / self.std))
        out = F.adaptive_avg_pool2d(F.relu(self.bn(out)), 1).flatten(1)
        return self.linear(out)                                    # logits


class ProfCNN(nn.Module):
    """Petit CNN du template (model_prof.py), pour relire son checkpoint d'origine (state_dict brut)."""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(3, 6, 5), nn.Conv2d(6, 16, 5)
        self.fc1, self.fc2, self.fc3 = nn.Linear(16 * 5 * 5, 120), nn.Linear(120, 84), nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2).flatten(1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))   # logits


class Net(nn.Module):
    """Classe lue par le correcteur : renvoie 10 log-probabilités par image."""

    model_file = "models/default_model.pth"                       # relatif à project_dir

    def __init__(self, width=64):
        super().__init__()
        self.config = {"arch": "preact18", "width": width}
        self.model = PreActResNet18(width)

    def forward(self, x):
        return F.log_softmax(self.model(x), dim=1)

    def logits(self, x):
        return self.model(x)

    def save(self, model_file, extra=None):
        """Même signature que le template : un chemin de FICHIER."""
        os.makedirs(os.path.dirname(os.path.abspath(model_file)), exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.model.state_dict(), "extra": extra or {}}, model_file)

    def load_for_testing(self, project_dir='./'):
        ckpt = torch.load(os.path.join(project_dir, Net.model_file), map_location="cpu", weights_only=True)
        legacy = "state_dict" not in ckpt                          # state_dict brut = checkpoint du prof
        config = {"arch": "prof_cnn"} if legacy else ckpt["config"]
        if config != self.config:
            # On reconstruit sur le device et le dtype COURANTS, ceux du .to(device) fait par le correcteur.
            p = next(self.parameters())
            self.model = (ProfCNN() if legacy else PreActResNet18(int(config["width"]))).to(p.device, p.dtype)
            self.config = config
        self.model.load_state_dict(ckpt if legacy else ckpt["state_dict"])
        return self.eval()
