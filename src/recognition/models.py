import torch
import torch.nn as nn 
import torch.nn.functional as F 


class NeuralNetwork(nn.Module):

    # image           conv1 (10 filters, each 1×5×5)     conv2 (20 filters, each 10×5×5)
    # [1,28,28]  ──►  [10,24,24] ─pool─► [10,12,12]  ──►  [20,8,8] ─pool─► [20,4,4]
    #                  10 simple features                  20 combos of those 10 features
    def __init__(self):
        super().__init__()
        # 1 channel (grayscale image) (28x28) px
        # 10 filters of size [5x5]
        # OUTPUT = 10 (24x24) px
        self.conv1 = nn.Conv2d(1,10, kernel_size=5)

        # 10 channels
        # 20 filters
        # OUTPUT = 20 (8x8) px
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)

        # probability of getting each value zeroed out during training = 0.5
        self.dropout = nn.Dropout(0.5)

        # the output of previous max-pool layer becomes the input layer
        # max-pool - divides 8x8 by 2 => 4 x 4
        # 28 ─conv1(5×5)─► 24 ─pool─► 12 ─conv2(5×5)─► 8 ─pool─► 4
        # 20 * 4 x 4 channels
        # 50 hidden nodes
        self.fc1 = nn.Linear(20 * 4 * 4, 50)
        self.fc2 = nn.Linear(50, 10)


    def forward(self, x):
        # Max-pool over the first Conv layer with kernel size = 2 = stride
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  # [N,10,12,12]
        
        # conv2(x) → dropout → max_pool2d(kernel=2, stride=2) → relu
        # Add drop-out layer after Conv layeer with kernel size = 2 = stride
        x = self.dropout(self.conv2(x))             # [N,20,8,8]
        
        # Add max-pool on the drop-out layer
        x = F.relu(F.max_pool2d(x, 2))              # [N,20,4,4]
        
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)
