#include <algorithm>
#include <iomanip>
#include <iostream>
#include <omp.h>

const int LIMIT = 500000;
const int CHUNK_COUNT = 16;
const int EXPECTED_PRIMES = 41538;
const int RUN_COUNT = 5;

// Check one number. A composite number has a factor at or below its square root.
bool is_prime(int number)
{
    if (number < 2)
    {
        return false;
    }

    for (int divisor = 2; divisor * divisor <= number; divisor++)
    {
        if (number % divisor == 0)
        {
            return false;
        }
    }

    return true;
}

// Include start, exclude stop. Adjacent chunks never count the same number twice.
int count_primes(int start, int stop)
{
    int count = 0;

    for (int number = start; number < stop; number++)
    {
        if (is_prime(number))
        {
            count++;
        }
    }

    return count;
}

int main()
{
    // Keep the requested team size fixed during each experiment.
    omp_set_dynamic(0);

    int workerCounts[3] = {1, 2, 4};
    int referenceCounts[CHUNK_COUNT] = {0};
    double baselineMs = 0;

    std::cout << std::fixed << std::setprecision(2);

    // Step 1. Choose a worker count and repeat the same workload five times.
    for (int test = 0; test < 3; test++)
    {
        int workers = workerCounts[test];
        double timesMs[RUN_COUNT] = {0};
        int totalPrimes = 0;

        for (int run = 0; run < RUN_COUNT; run++)
        {
            int counts[CHUNK_COUNT] = {0};
            int actualWorkers = 0;

            // Step 2. Time only the parallel work, including team setup and synchronization.
            double startTime = omp_get_wtime();

            #pragma omp parallel num_threads(workers)
            {
                // One thread records the team size so threads never write it together.
                #pragma omp single
                {
                    actualWorkers = omp_get_num_threads();
                }

                // A free worker takes one chunk at a time until all 16 are done.
                #pragma omp for schedule(dynamic, 1)
                for (int chunk = 0; chunk < CHUNK_COUNT; chunk++)
                {
                    int start = chunk * LIMIT / CHUNK_COUNT;
                    int stop = (chunk + 1) * LIMIT / CHUNK_COUNT;

                    // Each chunk owns a separate slot in the shared array.
                    counts[chunk] = count_primes(start, stop);
                }
            }

            // All workers have finished. The main thread can now read every slot.
            double endTime = omp_get_wtime();
            double elapsedSeconds = endTime - startTime;
            timesMs[run] = elapsedSeconds * 1000;

            // Step 3. Check the thread count and the total before accepting the result.
            if (actualWorkers != workers)
            {
                std::cerr << "Requested " << workers << " workers, got " << actualWorkers << "\n";
                return 1;
            }

            totalPrimes = 0;
            for (int chunk = 0; chunk < CHUNK_COUNT; chunk++)
            {
                totalPrimes = totalPrimes + counts[chunk];
            }

            if (totalPrimes != EXPECTED_PRIMES)
            {
                std::cerr << "Unexpected prime count: " << totalPrimes << "\n";
                return 1;
            }

            // The first one-worker run gives us an expected result for each chunk.
            if (workers == 1 && run == 0)
            {
                for (int chunk = 0; chunk < CHUNK_COUNT; chunk++)
                {
                    referenceCounts[chunk] = counts[chunk];
                }
            }
            else
            {
                for (int chunk = 0; chunk < CHUNK_COUNT; chunk++)
                {
                    if (counts[chunk] != referenceCounts[chunk])
                    {
                        std::cerr << "Prime count mismatch in chunk " << chunk << "\n";
                        return 1;
                    }
                }
            }
        }

        // Step 4. Sort the five times. The middle value is the median.
        std::sort(timesMs, timesMs + RUN_COUNT);
        double minimumMs = timesMs[0];
        double medianMs = timesMs[RUN_COUNT / 2];
        double maximumMs = timesMs[RUN_COUNT - 1];

        if (workers == 1)
        {
            baselineMs = medianMs;
        }

        double speedup = baselineMs / medianMs;

        std::cout << "Workers: " << workers << "\n";
        std::cout << "Primes: " << totalPrimes << "\n";
        std::cout << "Minimum time: " << minimumMs << " ms\n";
        std::cout << "Median time: " << medianMs << " ms\n";
        std::cout << "Maximum time: " << maximumMs << " ms\n";
        std::cout << "Speedup: " << speedup << "x\n\n";
    }

    return 0;
}
