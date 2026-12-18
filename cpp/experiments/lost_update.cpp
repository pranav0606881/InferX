#include <iostream>
#include <omp.h>

int main()
{
    omp_set_dynamic(0);

    const int initial = 10;
    int splitCounter = initial;
    int atomicCounter = initial;
    int workers = 0;

    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        {
            workers = omp_get_num_threads();
        }

        // Experiment 1. Each worker reads its own copy of the same value.
        int localCopy = 0;
        #pragma omp atomic read
        localCopy = splitCounter;

        // Nobody can write until both workers have read the counter.
        #pragma omp barrier

        localCopy = localCopy + 1;
        #pragma omp atomic write
        splitCounter = localCopy;

        // Experiment 2. Increment a separate counter in one atomic operation.
        #pragma omp atomic update
        atomicCounter++;
    }

    if (workers != 2)
    {
        std::cerr << "Need 2 workers, got " << workers << "\n";
        return 1;
    }

    const int expected = initial + workers;
    std::cout << "Workers: " << workers << "\n";
    std::cout << "Initial value: " << initial << "\n";
    std::cout << "Expected after two increments: " << expected << "\n";
    std::cout << "Separate atomic read and write: " << splitCounter << "\n";
    std::cout << "Atomic increment: " << atomicCounter << "\n";

    // The first experiment must lose one update. The second must keep both.
    if (splitCounter != initial + 1 || atomicCounter != expected)
    {
        std::cerr << "Unexpected counter result\n";
        return 1;
    }

    return 0;
}
