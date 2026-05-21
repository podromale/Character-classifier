#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "data.h"
#include "network.h"

int main()
{
    srand(time(NULL));

    printf("Чтение конфигурации...\n");
    Config cfg = parse_config("config.txt");
    printf("Слои: ");
    for (int i = 0; i < cfg.num_layers; i++)
    {
        printf("%d ", cfg.neurons[i]); 
    }
    printf("\nLearning Rate: %f\nL2 Регуляризация: %f\n", cfg.learning_rate, cfg.regularization);

    Network net;
    init_network(&net, &cfg);

    int input_size = cfg.neurons[0];
    int num_classes = cfg.neurons[cfg.num_layers - 1];
    printf("\n"); 
    // Выбор режима работы пользователем
    printf("Выберите режим работы программы:\n");
    printf("1. Обучить новую модель с нуля и сохранить\n");
    printf("2. Загрузить готовую модель из файла и протестировать\n");
    printf("Ваш выбор (1 или 2): ");
    
    int choice = 1;
    if (scanf("%d", &choice) != 1)
    {
        choice = 1;
    }

    if (choice == 1)
    {
        // Режим 1: полное обучение и сохранение
        double **x_train = NULL;
        int *y_train = NULL;
        int max_train_samples = 60000; // Кол-во примеров для обучения
        const char *train_file = "mnist_train.csv";

        printf("\nЗагрузка обучающего датасета из: %s\n", train_file);
        int num_train = load_mnist_csv(train_file, &x_train, &y_train, max_train_samples, input_size);

        if (num_train == 0)
        {
            printf("Ошибка: не удалось загрузить %s\n", train_file);
            free_network(&net);
            free_config(&cfg);
            return 1;
        }
        printf("Успешно загружено примеров для обучения: %d\n", num_train);

        double **x_aug = (double **)malloc(num_train * sizeof(double *));
        for (int i = 0; i < num_train; i++)
        {
            x_aug[i] = (double *)malloc(input_size * sizeof(double));
        }

        FILE *loss_file = fopen("loss_graph.txt", "w");
        fclose(fopen("heatmap.txt", "w"));
        int epochs = 20; // Эпох для обучения
        
        printf("\nНачало обучения...\n");

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            for (int i = 0; i < num_train; i++)
            {
                memcpy(x_aug[i], x_train[i], input_size * sizeof(double));
            }

            augment_and_add_noise_parallel(x_aug, num_train, input_size);

            double total_loss = 0.0;
            
            for (int i = 0; i < num_train; i++)
            {
                total_loss += train_step_sgd(&net, x_aug[i], y_train[i]);
            }

            double avg_loss = total_loss / num_train;
            
            if (loss_file)
            {
                fprintf(loss_file, "%d %f\n", epoch, avg_loss);
            }

            if (epoch % 5 == 0 || epoch == 1)
            {
            printf("Эпоха %3d | Loss (Кросс-энтропия): %.4f\n", epoch, avg_loss);
            // Передаем эпоху и класс последней картинки в обучающей выборке
            export_heatmap(&net, "heatmap.txt", epoch, y_train[num_train - 1]); 
            }
        }

        if (loss_file)
        {
            fclose(loss_file);
        }
        printf("Обучение завершено\n");

        // Сохраняем веса обученной модели
        printf("Сохранение обученных весов в файл model.bin... ");
        if (save_network(&net, "model.bin"))
        {
            printf("Успешно сохранено\n");
        }
        else
        {
            printf("Ошибка при сохранении файла\n");
        }

        // Освобождаем тренировочные данные
        for (int i = 0; i < num_train; i++)
        {
            free(x_train[i]);
            free(x_aug[i]);
        }
        free(x_train);
        free(x_aug);
        free(y_train);
    }
    else
    {
        // Режим 2: загрузка готовых весов из файла
        printf("\nЗагрузка обученных весов из файла model.bin... ");
        if (load_network(&net, "model.bin"))
        {
            printf("Успешно загружено\n");
        }
        else
        {
            printf("\nОшибка: файл модели 'model.bin' не найден или не совпадает с конфигурацией слоёв\n");
            printf("Пожалуйста, сначала запустите обучение (режим 1)\n");
            free_network(&net);
            free_config(&cfg);
            return 1;
        }
    }

    // Тестирование на соответственном датасете
    double **x_test = NULL;
    int *y_test = NULL;
    int max_test_samples = 10000; // Максимальное кол-во тестовых примеров
    const char *test_file = "mnist_test.csv";

    printf("\nЗагрузка тестового датасета из: %s\n", test_file);
    int num_test = load_mnist_csv(test_file, &x_test, &y_test, max_test_samples, input_size);

    if (num_test > 0)
    {
        printf("Успешно загружено примеров для тестирования: %d\n", num_test);
        printf("Оценка точности на тестовых данных...\n");

        int correct_predictions = 0;
        Layer *last_layer = &net.layers[net.num_layers - 1];

        for (int i = 0; i < num_test; i++)
        {
            forward_pass(&net, x_test[i]);

            int predicted_class = 0;
            double max_prob = last_layer->a[0];

            for (int c = 1; c < num_classes; c++)
            {
                if (last_layer->a[c] > max_prob)
                {
                    max_prob = last_layer->a[c];
                    predicted_class = c;
                }
            }

            if (predicted_class == y_test[i])
            {
                correct_predictions++;
            }
        }

        double accuracy = ((double)correct_predictions / num_test) * 100.0;
        printf("Точность на тестовой выборке: %.2f%% (%d из %d)\n", accuracy, correct_predictions, num_test);

        printf("\nПредсказанные вероятности для случайного тестового примера:\n");
        int rand_idx = rand() % num_test;
        
        forward_pass(&net, x_test[rand_idx]);
        
        printf("Истинный класс картинки: %d\n", y_test[rand_idx]);
        printf("Уверенность нейросети по классам:\n");
        for (int i = 0; i < num_classes; i++)
        {
            printf("Класс %d: %6.2f %%\n", i, last_layer->a[i] * 100.0);
        }
    }
    else
    {
        printf("Тестовый файл %s не найден.\n", test_file);
    }

    // Освобождение памяти
    if (num_test > 0)
    {
        for (int i = 0; i < num_test; i++)
        {
            free(x_test[i]);
        }
        free(x_test);
        free(y_test);
    }

    free_network(&net);
    free_config(&cfg);

    return 0;
}