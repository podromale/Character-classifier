CC = gcc
CFLAGS = -Wall -Wextra -O2 -pthread
LIBS = -lm

SRCS = main.c network.c math_utils.c data.c
OBJS = $(SRCS:.c=.o)

# Определение ОС 
ifeq ($(OS),Windows_NT)
    RM = del /Q /F
    TARGET = test.exe
else
    RM = rm -f
    TARGET = test
endif

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LIBS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	-$(RM) $(OBJS) $(TARGET) heatmap.txt loss_graph.txt model.bin