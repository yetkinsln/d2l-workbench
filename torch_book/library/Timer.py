# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 13:41:11 2025

@author: Yetkin
"""

import time

class Timer:
    """Kaydedilen birden çok işlemi yöneten bir kronometre."""
    def __init__(self):
        # İşlem sürelerini depolamak için bir liste
        self.times = [] 
        # En son başlatılan zamanı tutmak için bir değişken
        self.start_time = None
        # Timer'ı hemen başlatır
        self.start() 

    def start(self):
        """Kronometreyi başlatır."""
        # Başlangıç zamanını kaydeder
        self.start_time = time.time() 

    def stop(self):
        """Kronometreyi durdurur ve geçen süreyi listeye kaydeder.
        
        Returns:
            float: Başlatma ve durdurma arasındaki geçen süre.
        """
        # Başlangıç zamanından şu anki zamanı çıkararak geçen süreyi hesaplar
        end_time = time.time()
        elapsed_time = end_time - self.start_time
        
        # Süreyi listeye ekler ve başlangıç zamanını sıfırlar
        self.times.append(elapsed_time)
        self.start_time = None 
        
        return elapsed_time

    def sum(self):
        """Tüm kayıtlı sürelerin toplamını döndürür."""
        return sum(self.times)

    def avg(self):
        """Kayıtlı sürelerin ortalamasını döndürür."""
        return sum(self.times) / len(self.times)

    def cumsum(self):
        """Kayıtlı sürelerin kümülatif toplamını (birikimli toplam) döndürür."""
        # NumPy'nin olmadığı durumlarda manuel olarak kümülatif toplamı hesaplar
        s, res = 0, []
        for t in self.times:
            s += t
            res.append(s)
        return res