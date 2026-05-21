import matplotlib.pyplot as plt
import numpy as np

# 1. График Loss
plt.figure(figsize=(14, 6))

try:
    epochs_loss, losses = np.loadtxt("loss_graph.txt", unpack=True)
    plt.subplot(1, 2, 1)
    plt.plot(epochs_loss, losses, marker='o', color='red', linewidth=2)
    plt.title("График функции потерь")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.grid(True, linestyle='--', alpha=0.7)
except Exception as e:
    print("Ошибка loss_graph.txt:", e)

# 2. Матрица активаций N x 512
try:
    # Загружаем данные: строка = [epoch, label, neuron1, neuron2, ..., neuron512]
    data = np.loadtxt("heatmap.txt")
    if data.ndim == 1:
        data = data.reshape(1, -1)
        
    epochs_heat = data[:, 0]
    labels = data[:, 1]
    activations = data[:, 2:] # Берем только 512 столбцов нейронов

    plt.subplot(1, 2, 2)
    # aspect='auto' растянет 5 строк так, чтобы они заполнили весь график по высоте
    plt.imshow(activations, cmap='viridis', aspect='auto', interpolation='none')
    
    # Настраиваем оси
    plt.colorbar(label="Сила активации")
    plt.xlabel("Индексы нейронов (0 - 511)")
    
    
    # Создаем красивые подписи для оси Y (Эпоха 5, Цифра: 3)
    y_ticks_labels = [f"Эпоха {int(ep)}\nЦифра: {int(lbl)}" for ep, lbl in zip(epochs_heat, labels)]
    plt.yticks(ticks=np.arange(len(epochs_heat)), labels=y_ticks_labels)
    
    plt.title("Активность 512 нейронов скрытого слоя")
except Exception as e:
    print("Ошибка heatmap.txt:", e)

plt.tight_layout()
plt.show()