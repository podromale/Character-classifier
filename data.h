#ifndef DATA_H
#define DATA_H

// Структура для хранения всех настроек нейросети
typedef struct
{
    int *neurons;           // Динамический массив, хранящий кол-во нейронов для каждого слоя
    int num_layers;         // Общее количество слоев в сети
    double learning_rate;   // Скорость обучения (насколько сильно меняем веса за шаг)
    double regularization;  // Коэффициент L2-регуляризации (штраф за большие веса)
} Config;

// Читает текстовый файл конфигурации и заполняет структуру Config
Config parse_config(const char *filename);

// Освобождает память, выделенную под массив neurons внутри структуры Config
void free_config(Config *cfg);

// Загружает картинки и ответы из CSV-файла в память
// Используются тройные указатели, так как мы передаем 2D-массив по ссылке, чтобы изменить его внутри функции
// Возвращает количество успешно считанных примеров
int load_mnist_csv(const char *filename, double ***x_out, int **y_out, int max_samples, int input_size);

// Управляет потоками: раздает каждой картинке свой поток для параллельного наложения шума и сдвига
void augment_and_add_noise_parallel(double **x, int samples, int input_size);

#endif