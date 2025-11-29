################################################################################
# Makefile para o projeto Spotify K-Means
# Suporta compilação de versões: OpenMP GPU
################################################################################

# Compiladores
CC = gcc

# Flags comuns
CFLAGS_BASE = -O3 -g -Wall
LDFLAGS = -lm

# Arquivos fonte
KMEANS_OMP = kmeans_openmp.c
SPOTIFY_OMP = spotify_kmeans_openmp.c

# Executáveis
EXE_OMP = spotify_kmeans_omp

################################################################################
# ALVOS
################################################################################

# Alvo padrão
all: openmp 
	@echo ""
	@echo "=========================================="
	@echo "Compilação concluída!"
	@echo "=========================================="
	@echo "Executáveis gerados:"
	@echo "  - $(EXE_OMP)  (OpenMP)"
	@echo ""

# Versão OPENMP GPU
openmp: $(EXE_OMP)

$(EXE_OMP): $(KMEANS_OMP) $(SPOTIFY_OMP) kmeans.h
	@echo "Compilando versão OpenMP..."
	$(CC) $(CFLAGS_BASE) -fopenmp -foffload=nvptx-none $(KMEANS_OMP) $(SPOTIFY_OMP) -o $(EXE_OMP) $(LDFLAGS)
	@echo "✓ $(EXE_OMP) compilado com sucesso"


# Limpeza
clean:
	@echo "Limpando arquivos compilados..."
	@rm -f *.o $(EXE_OMP)
	@echo "✓ Limpeza concluída"


.PHONY: all openmp clean 
