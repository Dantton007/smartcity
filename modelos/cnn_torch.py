from torch import nn


class CNN(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.conv1=nn.Conv2d(3,16,3,padding=1)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.features=nn.Sequential(self.conv1,nn.ReLU(),nn.MaxPool2d(2),self.conv2,nn.ReLU(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,classes))
    def forward(self,x): return self.head(self.features(x))
