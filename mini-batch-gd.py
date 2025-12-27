import numpy as np

# Rastgele veri üretimi
np.random.seed(42)
X = np.linspace(0, 10, 100)
y = 3 * X + 2 + np.random.randn(100) * 1.0  # y = 3x + 2 + noise

# Parametreleri başlat
w = np.random.randn()
b = np.random.randn()

# Öğrenme oranı ve minibatch boyutu
lr = 0.01
batch_size = 16
epochs = 100

# Eğitim döngüsü
for epoch in range(epochs):
    # Veriyi karıştır
    indices = np.random.permutation(len(X))
    X_shuffled, y_shuffled = X[indices], y[indices]
    
    # Batch'lere böl
    for i in range(0, len(X), batch_size):
        X_batch = X_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        
        # Tahmin
        y_pred = w * X_batch + b
        
        # Kayıp fonksiyonu (MSE)
        loss = np.mean((y_pred - y_batch)**2)
        
        # Gradyanlar
        dw = (2 / batch_size) * np.sum((y_pred - y_batch) * X_batch)
        db = (2 / batch_size) * np.sum((y_pred - y_batch))
        
        # Güncelleme
        w -= lr * dw
        b -= lr * db
    
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1:03d} | Loss: {loss:.4f} | w={w:.3f} | b={b:.3f}")
