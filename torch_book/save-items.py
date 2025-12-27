# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 15:10:56 2025

@author: Yetkin
"""

import torch
from torch import nn

"""
x = torch.arange(4)
torch.save(x, 'x-file')

x2 = torch.load('x-file')
print(x2)



y = torch.zeros(4)
torch.save([x, y],'x-files')
x2, y2 = torch.load('x-files')




mydict = {'x': x, 'y': y}
torch.save(mydict, 'mydict')
mydict2 = torch.load('mydict')
mydict2
"""

torch.save(net.state_dict(), 'mlp.params')

clone = MLP()
clone.load_state_dict(torch.load('mlp.params'))
clone.eval()