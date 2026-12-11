def construir(classes,estrategia,pretreinado=True):
    from torchvision.models import resnet18,ResNet18_Weights
    from torch import nn
    m=resnet18(weights=ResNet18_Weights.DEFAULT if estrategia!='zero' and pretreinado else None)
    if estrategia!='zero':
        for p in m.parameters(): p.requires_grad=False
    if estrategia=='parcial':
        for p in m.layer4.parameters(): p.requires_grad=True
    m.fc=nn.Linear(m.fc.in_features,classes)
    return m
