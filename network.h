#ifndef NETWORK_H
#define NETWORK_H

#include "data.h"

// Структура, описывающая один слой связей между нейронами
typedef struct
{
    int in_size;     // Количество нейронов на входе в слой
    int out_size;    // Количество нейронов на выходе 
    double *w;       // Веса связей (матрица, вытянутая в 1D массив для скорости)
    double *b;       // Смещения (bias), добавляются к каждому нейрону
    double *z;       // "Сырой" сигнал до функции активации (z = w*x + b)
    double *a;       // Сигнал после функции активации
    double *dw;      // Градиенты (ошибки) весов, вычисленные при обратном проходе
    double *db;      // Градиенты (ошибки) смещений
} Layer;

// Структура, описывающая всю нейросеть целиком
typedef struct
{
    Layer *layers;   // Динамический массив слоев
    int num_layers;  // Количество слоев связей (на 1 меньше, чем слоев нейронов)
    double lr;       // Шаг обучения (Learning Rate), берется из конфига
    double lambda;   // Коэффициент L2-регуляризации, берется из конфига
} Network;

// Выделяет память под все слои и инициализирует веса
void init_network(Network *net, Config *cfg);

// Освобождает всю память, занятую сетью
void free_network(Network *net);

// Прямой проход: пропускает картинку через сеть и выдает предсказание
void forward_pass(Network *net, double *input);

// Шаг обучения: делает прямой проход, считает ошибку, делает обратный проход и обновляет веса
// Возвращает значение функции потерь (кросс-энтропия)
double train_step_sgd(Network *net, double *input, int target_class);

// Выгружает активации первого скрытого слоя в текстовый файл 
void export_heatmap(Network *net, const char *filename, int epoch, int label);

// Сохраняет обученную структуру и все веса в бинарный файл
int save_network(Network *net, const char *filename);

// Загружает веса из бинарного файла обратно в оперативную память
int load_network(Network *net, const char *filename);

#endif