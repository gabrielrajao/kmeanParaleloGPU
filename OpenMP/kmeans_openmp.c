/*-------------------------------------------------------------------------
 * kmeans.c - Versão com OpenMP rodando na GPU (target offloading)
 *-------------------------------------------------------------------------*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kmeans.h"

/*
 * update_r - agora roda na GPU
 */
static void update_r(kmeans_config *config) {

    int num_objs = config->num_objs;
    int k = config->k;

    Pointer *objs = config->objs;
    Pointer *centers = config->centers;
    int *clusters = config->clusters;

    // [GPU] Enviar dados para GPU e paralelizar lá
    #pragma omp target teams distribute parallel for \
        map(to: objs[0:num_objs], centers[0:k]) \
        map(from: clusters[0:num_objs]) \
        firstprivate(num_objs, k) schedule(guided, 128)
    for (int i = 0; i < num_objs; i++) {

        if (!objs[i]) {
            clusters[i] = KMEANS_NULL_CLUSTER;
            continue;
        }

        double curr_distance = config->distance_method(objs[i], centers[0]);
        int curr_cluster = 0;

        for (int cluster = 1; cluster < k; cluster++) {
            double d = config->distance_method(objs[i], centers[cluster]);
            if (d < curr_distance) {
                curr_distance = d;
                curr_cluster = cluster;
            }
        }

        clusters[i] = curr_cluster;
    }
}

/*
 * update_means - depende da sua implementação da centroid_method
 */
static void update_means(kmeans_config *config) {

    int k = config->k;
    Pointer *objs = config->objs;
    int *clusters = config->clusters;
    int num_objs = config->num_objs;

    #pragma omp target teams distribute parallel for \
        map(to: objs[0:num_objs], clusters[0:num_objs]) \
        map(tofrom: config->centers[0:k])
    for (int i = 0; i < k; i++) {
        config->centroid_method(objs, clusters, num_objs, i, config->centers[i]);
    }
}

/*
 * KMEANS principal
 */
kmeans_result kmeans(kmeans_config *config) {
    int iterations = 0;

    size_t clusters_sz = sizeof(int) * config->num_objs;
    int *clusters_last = kmeans_malloc(clusters_sz);

    memset(config->clusters, 0, clusters_sz);

    if (!config->max_iterations)
        config->max_iterations = KMEANS_MAX_ITERATIONS;

    while (1) {

        // [GPU] Copiar estado atual
        memcpy(clusters_last, config->clusters, clusters_sz);

        update_r(config);      // roda na GPU
        update_means(config);  // roda na GPU

        // convergiu?
        if (!memcmp(clusters_last, config->clusters, clusters_sz)) {
            kmeans_free(clusters_last);
            config->total_iterations = iterations;
            return KMEANS_OK;
        }

        if (iterations++ > config->max_iterations) {
            kmeans_free(clusters_last);
            config->total_iterations = iterations;
            return KMEANS_EXCEEDED_MAX_ITERATIONS;
        }
    }

    kmeans_free(clusters_last);
    return KMEANS_ERROR;
}
