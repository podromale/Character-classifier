#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h> 

#define MAX_LINE 10000 // Максимальная длина одной строки

// Определяем количество потоков
#define NUM_THREADS 8

Config parse_config(const char *filename) // Читаем конфигурацию
{
    Config cfg;
    cfg.neurons = NULL;
    cfg.num_layers = 0;
    
    // Задаем "невозможные" начальные значения для проверки
    cfg.learning_rate = -1.0;
    cfg.regularization = -1.0;

    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Ошибка: не удалось открыть конфигурационный файл %s\n", filename);
        exit(1);
    }

    char line[256];
    // Чтение параметров
    while (fgets(line, sizeof(line), file))
    {
        if (strncmp(line, "neurons:", 8) == 0)
        {
            char *token = strtok(line + 8, ", ");
            while (token != NULL)
            {
                cfg.num_layers++;
                cfg.neurons = realloc(cfg.neurons, cfg.num_layers * sizeof(int));
                cfg.neurons[cfg.num_layers - 1] = atoi(token);
                token = strtok(NULL, ", \n");
            }
        }
        else if (strncmp(line, "learning_rate:", 14) == 0)
        {
            cfg.learning_rate = atof(line + 14);
        }
        else if (strncmp(line, "regularization:", 15) == 0)
        {
            cfg.regularization = atof(line + 15);
        }
    }
    fclose(file);

    // Проверка на корректность параметров
    if (cfg.num_layers == 0)
    {
        printf("Ошибка: не указано кол-во нейронов. Задайте параметр 'neurons:' в файле %s\n", filename);
        exit(1);
    }
    if (cfg.learning_rate < 0.0)
    {
        printf("Ошибка: не указана скорость обучения. Задайте параметр 'learning_rate:' в файле %s\n", filename);
        exit(1);
    }
    if (cfg.regularization < 0.0)
    {
        printf("Ошибка: не указана регуляризация. Задайте параметр 'regularization:' в файле %s\n", filename);
        exit(1);
    }

    return cfg;
}

void free_config(Config *cfg)
{
    if (cfg->neurons)
    {
        free(cfg->neurons);
    }
}

int load_mnist_csv(const char *filename, double ***x_out, int **y_out, int max_samples, int input_size)
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Ошибка: не удалось открыть датасет %s\n", filename);
        return 0;
    }

    // Выделяем память под массив указателей на картинки и массив правильных ответов
    *x_out = (double **)malloc(max_samples * sizeof(double *));
    *y_out = (int *)malloc(max_samples * sizeof(int));

    char line[MAX_LINE];
    
    // Пропускаем самую первую строку (в ней указан формат столбцов)
    fgets(line, sizeof(line), file);
    
    int cnt = 0;
    // Читаем строки, пока не кончится файл или не достигнем лимита строки
    while (fgets(line, sizeof(line), file) && cnt < max_samples)
    {
        // Выделяем память под 784 пикселя одной картинки
        (*x_out)[cnt] = (double *)malloc(input_size * sizeof(double));
        
        char *ptr = line;
        // С помощью strtol читаем число до запятой и сдвигаем указатель ptr дальше
        // Первое число в строке - правильный ответ (от 0 до 9)
        (*y_out)[cnt] = strtol(ptr, &ptr, 10);
        
        // Читаем оставшиеся пиксели
        for (int j = 0; j < input_size; j++)
        {
            ptr++; // Пропускаем запятую
            double pixel = strtol(ptr, &ptr, 10);
            // Нормализация: делим цвет от 0 до 255 на 255.0, чтобы получить значения от 0.0 до 1.0
            (*x_out)[cnt][j] = pixel / 255.0; 
        }
        cnt++;
    }
    fclose(file);
    return cnt;
}

// Новая структура: мы передаем не одну картинку, а "бакет" (от start до end)
typedef struct {
    double **x;           // Массив всех картинок
    int start_idx;        // Индекс начала бакета
    int end_idx;          // Индекс конца бакета
    int input_size;       // Размер картинки (784)
    unsigned int seed;    // Личный генератор случайностей для этого потока
} ThreadChunk;

// Функция, которая выполняется внутри потока
void *augment_worker(void *arg)
{
    ThreadChunk *chunk = (ThreadChunk *)arg;
    unsigned int seed = chunk->seed; // Забираем личный seed, чтобы не блокировать другие потоки

    // Поток бежит только по своему куску данных (например, от 0 до 7500)
    for (int img_idx = chunk->start_idx; img_idx < chunk->end_idx; img_idx++)
    {
        double *img = chunk->x[img_idx];
        int size = chunk->input_size;

        // Везде используем rand_r(&seed) вместо rand()
        // Это потокобезопасная версия, она не ждет другие потоки
        
        // Аугментация (сдвиг) - применяем только к 20% картинок 
        if (rand_r(&seed) % 100 < 20)
        {
            int shift = (rand_r(&seed) % 5) - 2; // -2, -1, 0, 1 или 2
            if (shift != 0)
            {
                double temp[784] = {0}; 
                for (int i = 0; i < size; i++)
                {
                    int new_pos = i + shift;
                    if (new_pos >= 0 && new_pos < size)
                    {
                        temp[new_pos] = img[i];
                    }
                }
                for (int i = 0; i < size; i++)
                {
                    img[i] = temp[i];
                }
            }
        }

        // Генерация шума
        int noise_pixels = (size * ((rand_r(&seed) % 6) + 5)) / 100;
        for (int i = 0; i < noise_pixels; i++)
        {
            int idx = rand_r(&seed) % size;
            double noise = ((double)rand_r(&seed) / RAND_MAX) * 0.4 - 0.2; 
            img[idx] += noise;
            
            if (img[idx] < 0.0) img[idx] = 0.0;
            if (img[idx] > 1.0) img[idx] = 1.0;
        }
    }

    return NULL;
}

// Главная функция многопоточности
void augment_and_add_noise_parallel(double **x, int samples, int input_size)
{
    pthread_t threads[NUM_THREADS];
    ThreadChunk chunks[NUM_THREADS];

    // Вычисляем размер одного бакета (например: 60000 / 8 = 7500)
    int chunk_size = samples / NUM_THREADS;

    for (int i = 0; i < NUM_THREADS; i++)
    {
        chunks[i].x = x;
        chunks[i].start_idx = i * chunk_size;
        // Последний поток забирает остаток, если картинки не делятся ровно на 8
        chunks[i].end_idx = (i == NUM_THREADS - 1) ? samples : (i + 1) * chunk_size;
        chunks[i].input_size = input_size;
        // Уникальный seed для каждого потока
        chunks[i].seed = (unsigned int)(time(NULL) + i); 

        pthread_create(&threads[i], NULL, augment_worker, &chunks[i]);
    }

    // Ждем завершения наших 8 потоков
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join(threads[i], NULL);
    }
}