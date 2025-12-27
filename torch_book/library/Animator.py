# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 12:29:22 2025

@author: Yetkin
"""

import matplotlib.pyplot as plt
from IPython import display
from matplotlib_inline import backend_inline

def use_svg_display():
    backend_inline.set_matplotlib_formats('svg')

class Animator:
    """Training sırasında çizimleri dinamik olarak günceller."""
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        
        use_svg_display()
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes]
        
        # Parametreleri sakla
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.legend = legend
        self.xlim = xlim
        self.ylim = ylim
        self.xscale = xscale
        self.yscale = yscale
        self.fmts = fmts
        
        self.X = []
        self.Y = []
    
    def add(self, x, y):
        """Yeni veri noktası ekler."""
        if not isinstance(y, (list, tuple)):
            y = [y]
        n = len(y)
        
        # X ekseninde otomatik ilerleme
        if x is None:
            x = [self.X[-1][0] + 1] if self.X else [0]
        elif not isinstance(x, (list, tuple)):
            x = [x] * n
        
        # X ve Y kayıt
        if not self.X:
            self.X = [[] for _ in range(n)]
            self.Y = [[] for _ in range(n)]
        
        for i, (a, b) in enumerate(zip(x, y)):
            self.X[i].append(a)
            self.Y[i].append(b)
        
        # Çizimi güncelle
        self._draw()
    
    def _draw(self):
        display.clear_output(wait=True)
        
        for ax in self.axes:
            ax.clear()
        
        for i, ax in enumerate(self.axes):
            for x, y, fmt in zip(self.X, self.Y, self.fmts):
                ax.plot(x, y, fmt)
            
            ax.set_xlabel(self.xlabel)
            ax.set_ylabel(self.ylabel)
            ax.set_xscale(self.xscale)
            ax.set_yscale(self.yscale)
            
            if self.xlim:
                ax.set_xlim(self.xlim)
            if self.ylim:
                ax.set_ylim(self.ylim)
            
            if self.legend:
                ax.legend(self.legend)
        
        display.display(self.fig)
