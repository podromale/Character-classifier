#include "network.h"
#include "math_utils.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

void init_network(Network *net, Config *cfg)
{
    // Количество слоев связей на 1 меньше, чем самих уровней нейронов
    net->num_layers = cfg->num_layers - 1;
    net->lr = cfg->learning_rate;
    net->lambda = cfg->regularization;
    
    // Выделяем память под массив структур Layer
    net->layers = (Layer *)malloc(net->num_layers * sizeof(Layer));

    for (int l = 0; l < net->num_layers; l++)
    {
        Layer *layer = &net->layers[l];
        layer->in_size = cfg->neurons[l];
        layer->out_size = cfg->neurons[l + 1];

        // Размер матрицы весов = (входы * выходы)
        int w_size = layer->in_size * layer->out_size;
        
        // Выделяем память под параметры текущего слоя
        layer->w = (double *)malloc(w_size * sizeof(double));
        layer->b = (double *)calloc(layer->out_size, sizeof(double)); 
        layer->z = (double *)malloc(layer->out_size * sizeof(double));
        layer->a = (double *)malloc(layer->out_size * sizeof(double));
        layer->dw = (double *)malloc(w_size * sizeof(double));
        layer->db = (double *)malloc(layer->out_size * sizeof(double));

        // Инициализация: заполняем веса случайными числами с помощью he_init
        for (int i = 0; i < w_size; i++)
        {
            layer->w[i] = he_init(layer->in_size);
        }
    }
}

void free_network(Network *net)
{
    for (int l = 0; l < net->num_layers; l++)
    {
        free(net->layers[l].w);
        free(net->layers[l].b);
        free(net->layers[l].z);
        free(net->layers[l].a);
        free(net->layers[l].dw);
        free(net->layers[l].db);
    }
    free(net->layers);
}

void forward_pass(Network *net, double *input)
{
    // Изначально вход сети - это сама картинка
    double *current_input = input;

    // Идем от первого слоя к последнему
    for (int l = 0; l < net->num_layers; l++)
    {
        Layer *layer = &net->layers[l];
        
        // Умножаем входы на веса и прибавляем смещение: Z = W * X + b
        for (int i = 0; i < layer->out_size; i++)
        {
            layer->z[i] = layer->b[i];
            for (int j = 0; j < layer->in_size; j++)
            {
                // Формула для доступа к элементу 2D матрицы, вытянутой в 1D массив
                layer->z[i] += layer->w[i * layer->in_size + j] * current_input[j];
            }
        }

        // Применение функций активации
        if (l == net->num_layers - 1)
        {
            // Если слой последний, превращаем "сырые" сигналы в проценты
            softmax(layer->z, layer->a, layer->out_size);
        }
        else
        {
            // Для скрытых слоев отсекаем отрицательные сигналы
            relu(layer->z, layer->a, layer->out_size);
        }

        // Выход текущего слоя становится входом для следующего
        current_input = layer->a;
    }
}

double train_step_sgd(Network *net, double *input, int target_class)
{
    // 1) Прямой проход: получаем предсказание сети
    forward_pass(net, input);
    
    // Считаем ошибку предсказания
    // Берем предсказанную вероятность для правильного класса и берем от нее -log.
    Layer *last_layer = &net->layers[net->num_layers - 1];
    double loss = -log(last_layer->a[target_class] + 1e-9);

    // 2) Вычисление градиента выходного слоя
    double *dz = (double *)malloc(last_layer->out_size * sizeof(double));
    for (int i = 0; i < last_layer->out_size; i++)
    {
        dz[i] = last_layer->a[i];
        // Математическое свойство производной Softmax + кросс-энтропии:
        // Ошибка = предсказание - 1 (для правильного класса) и предсказание - 0 (для остальных).
        if (i == target_class)
        {
            dz[i] -= 1.0;
        }
    }

    // 3) Обратное распространение ошибки
    // Идем от конца сети к началу
    for (int l = net->num_layers - 1; l >= 0; l--)
    {
        Layer *layer = &net->layers[l];
        // Вход текущего слоя - это активация предыдущего (или сама картинка если первый)
        double *prev_a = (l > 0) ? net->layers[l - 1].a : input;

        double *dz_prev = NULL;
        if (l > 0)
        {
            dz_prev = (double *)calloc(layer->in_size, sizeof(double)); // Готовим массив для ошибки, уходящей назад
        }

        // Считаем градиенты (насколько сильно нужно изменить каждый вес)
        for (int i = 0; i < layer->out_size; i++)
        {
            layer->db[i] = dz[i]; // Ошибка смещения равна самой ошибке нейрона

            for (int j = 0; j < layer->in_size; j++)
            {
                int w_idx = i * layer->in_size + j;
                // Градиент веса = Ошибка нейрона * Входящий сигнал
                layer->dw[w_idx] = dz[i] * prev_a[j];

                // "Прокидываем" ошибку дальше назад (на предыдущий слой)
                if (l > 0)
                {
                    dz_prev[j] += layer->w[w_idx] * dz[i];
                }
            }
        }

        // Применяем производную функции активации
        if (l > 0)
        {
            // Обнуляем ошибку для тех нейронов предыдущего слоя, которые были "мертвы" (ReLU выдал 0)
            relu_deriv(prev_a, dz_prev, layer->in_size);
            free(dz);
            dz = dz_prev; // Переключаем указатель ошибки на следующий шаг цикла
        }

        // 4) Оптимизация, обновление весов: SGD + L2
        for (int i = 0; i < layer->out_size; i++)
        {
            // Идём в сторону уменьшения ошибки
            layer->b[i] -= net->lr * layer->db[i];

            for (int j = 0; j < layer->in_size; j++)
            {
                int w_idx = i * layer->in_size + j;
                // Формула с L2-регуляризацией: помимо самой ошибки, мы штрафуем вес, если он слишком большой
                double gradient_with_l2 = layer->dw[w_idx] + net->lambda * layer->w[w_idx];
                layer->w[w_idx] -= net->lr * gradient_with_l2;
            }
        }
    }
    
    if (dz)
    {
        free(dz);
    }
    return loss;
}

void export_heatmap(Network *net, const char *filename, int epoch, int label)
{
    FILE *f = fopen(filename, "a");
    if (f)
    {
        // Записываем эпоху и правильный класс первыми двумя числами
        fprintf(f, "%d %d ", epoch, label);
        
        Layer *hidden = &net->layers[0];
        for (int i = 0; i < hidden->out_size; i++)
        {
            fprintf(f, "%f ", hidden->a[i]);
        }
        fprintf(f, "\n");
        fclose(f);
    }
}

int save_network(Network *net, const char *filename)
{
    // Открываем файл на бинарную запись (wb)
    FILE *f = fopen(filename, "wb");
    if (!f)
    {
        return 0;
    }

    // Сохраняем кол-во слоев
    fwrite(&net->num_layers, sizeof(int), 1, f);

    // Сохраняем параметры каждого слоя
    for (int l = 0; l < net->num_layers; l++)
    {
        Layer *layer = &net->layers[l];
        fwrite(&layer->in_size, sizeof(int), 1, f);
        fwrite(&layer->out_size, sizeof(int), 1, f);
        // Записываем массивы весов и смещений целиком
        fwrite(layer->w, sizeof(double), layer->in_size * layer->out_size, f);
        fwrite(layer->b, sizeof(double), layer->out_size, f);
    }

    fclose(f);
    return 1;
}

int load_network(Network *net, const char *filename)
{
    // Открываем на бинарное чтение (rb)
    FILE *f = fopen(filename, "rb");
    if (!f)
    {
        return 0;
    }

    int file_num_layers;
    // Если в файле другое кол-во слоев, чем мы создали по конфигу
    if (fread(&file_num_layers, sizeof(int), 1, f) != 1 || file_num_layers != net->num_layers)
    {
        fclose(f);
        return 0; 
    }

    for (int l = 0; l < net->num_layers; l++)
    {
        Layer *layer = &net->layers[l];
        int file_in_size, file_out_size;

        // Проверяем, совпадают ли размеры матриц
        if (fread(&file_in_size, sizeof(int), 1, f) != 1 || file_in_size != layer->in_size ||
            fread(&file_out_size, sizeof(int), 1, f) != 1 || file_out_size != layer->out_size)
        {
            fclose(f);
            return 0; 
        }

        // Загружаем сохраненные веса поверх инициализированных случайных
        if (fread(layer->w, sizeof(double), layer->in_size * layer->out_size, f) != (size_t)(layer->in_size * layer->out_size) ||
            fread(layer->b, sizeof(double), layer->out_size, f) != (size_t)layer->out_size)
        {
            fclose(f);
            return 0; 
        }
    }

    fclose(f);
    return 1;
}